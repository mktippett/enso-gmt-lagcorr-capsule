# %% [markdown]
# # Lag correlation of Niño-3.4 with GMST and TMST
#
# GMST and TMST are the global and tropical (±22.5°) mean surface temperature.
#
# | Figure | Output |
# |---|---|
# | Fig. 1 | `figures/lag-corr-without-seasonality-mini.pdf` |
# | Fig. 2 | `figures/lag-corr-with-seasonality-2-lines.pdf` |
# | Fig. S4 | `figures/lag-corr-with-seasonality-2-lines-detrended.pdf` |
# | Fig. S5 | `figures/lag-corr-with-ave-seasonality-mini.pdf` |
#
# Significance: two-sided bootstrap p-values from 1000 resamples (seed 42);
# June–May year blocks are resampled, except for tendencies, where individual
# months are.

# %%
import matplotlib as mpl
import numpy as np

from config import LMAX
from lib import (FIG_LETTERS, M_STR, MONTH_STR, ac_by_month_ci, ac_ci,
                 add_significance_marker_legend, lagged, load_series, my_diff, plt, savefig)

MS = 4          # marker size
ALPHA = 0.05
MONTH_ROLL = -5  # put June first
TAB20 = mpl.colormaps["tab20"].colors
COLORS12 = [
    '#E58606', '#5D69B1', '#52BCA3', '#99C945',
    '#CC61B0', '#24796C', '#DAA51B', '#2F8AC4',
    '#764E9F', '#ED645A', '#CC3A8E', '#A5AA99',
]


def make_pairs(ds):
    """(label, x, y, color, linestyle, marker): Niño-3.4 x vs lagged y."""
    lag = lagged(ds)
    return [
        ("global",             ds.n34a,         lag.gmt,                  TAB20[7], "-", "o"),
        ("detrended global",   ds.n34a_detrend, lag.gmt_detrend,          TAB20[6], "-", "o"),
        ("tropical",           ds.n34a,         lag.gmt_tropical,         TAB20[1], "-", "o"),
        ("detrended tropical", ds.n34a_detrend, lag.gmt_tropical_detrend, TAB20[0], "-", "o"),
    ]


ds = load_series()
pairs = make_pairs(ds)
lags = np.arange(LMAX)


# %% [markdown]
# ## Fig. 1: all months pooled, levels and tendencies

# %%
def fig_without_seasonality_mini(pairs, lags):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    label_here = ['GMST', 'detrended GMST', 'TMST', 'detrended TMST']

    ax = axs[0]
    for iline, (label, x, y, color, ls, mk) in enumerate(pairs):
        c, lower, upper, p = ac_ci(x, y, dim="time", method='block', alpha=ALPHA)
        ax.plot(lags, c, mk, color=color, linestyle=ls, label=label_here[iline], lw=1, ms=MS, markerfacecolor="none")
        sig = p < ALPHA
        ax.plot(lags[sig], c[sig], mk, ms=MS, color=color)
    ax.set_xticks(np.arange(LMAX, step=3))
    ax.set_xlabel("lag [months]")
    ax.set_ylabel("correlation")
    ax.set_title("(a) Lag correlation with Nino-3.4")
    ax.legend(ncols=1, fontsize=8)
    add_significance_marker_legend(ax, loc="lower left", sig_label=f"Significant ({100 * ALPHA:1.0g}%)")

    ax = axs[1]
    for iline, (label, x, y, color, ls, mk) in enumerate(pairs):
        y = my_diff(y)
        c, lower, upper, p = ac_ci(x, y, dim="time", method='iid', alpha=ALPHA)
        ax.plot(lags, c, mk, color=color, linestyle=ls, label=label_here[iline], lw=1, ms=MS, markerfacecolor="none")
        sig = p < ALPHA
        ax.plot(lags[sig], c[sig], mk, ms=MS, color=color)
    ax.set_xticks(np.arange(LMAX, step=3))
    ax.set_xlabel("lag [months]")
    ax.set_ylabel("correlation")
    ax.set_title("(b) Lag correlation of tendencies with Nino-3.4")
    ax.legend(ncols=1, fontsize=8)
    add_significance_marker_legend(ax, loc="lower right", sig_label=f"Significant ({100 * ALPHA:1.0g}%)")

    savefig(fig, 'lag-corr-without-seasonality-mini.pdf', format='pdf')


fig_without_seasonality_mini(pairs, lags)


# %% [markdown]
# ## Fig. 2 and Fig. S4: by base month
#
# Fig. 2 (not detrended): panel (a) takes the y limits of panel (b).
# Fig. S4 (detrended): both panels span the union of their limits.

# %%
def fig_with_seasonality_2_lines(pairs_here, label_here, outname, common_ylim):
    """Correlation by base month (one line per month) vs target month.
    Filled markers p < 0.01, open 0.01 <= p < 0.05."""
    max_lag = LMAX
    target = np.arange(max_lag).reshape(max_lag, 1) + np.arange(12).reshape(1, 12)
    m_str_rolled = np.roll(4 * M_STR, MONTH_ROLL)[: (max_lag + 12)]

    fig, axs = plt.subplots(1, 2, sharex=False, sharey=False, figsize=(11, 4.5), constrained_layout=True)
    for irow, (label, x, y, color, ls, mk) in enumerate(pairs_here):
        y = y.isel(lag=slice(0, max_lag))
        ax = axs[irow]
        ax.set_prop_cycle(color=COLORS12)

        result = ac_by_month_ci(x, y, alpha=0.05)
        c, lower, upper, p = [da.roll(month=MONTH_ROLL) for da in result]

        lines = ax.plot(target, c.T)
        colors = np.array([line.get_color() for line in lines])
        marker_colors = np.broadcast_to(colors[None, :], c.T.shape)

        dot = p.T < 0.01
        ax.scatter(target[dot], c.values.T[dot], s=0.9*MS**2, c=marker_colors[dot])
        dot = (p.T >= 0.01) & (p.T < 0.05)
        ax.scatter(target[dot], c.values.T[dot], s=0.9*MS**2, facecolors="none", edgecolors=marker_colors[dot])

        ax.legend(np.roll(MONTH_STR, MONTH_ROLL), title="Base month", ncols=3, fontsize=8,
                  loc='upper right', title_fontsize=8)
        ax.set_xticks(np.arange(max_lag + 12), m_str_rolled[: (max_lag + 12)], fontfamily="DejaVu Sans Mono")
        ax.set_title(FIG_LETTERS[irow] + 'Nino-3.4 correlation with ' + label_here[irow])
        for xv in [11, 12, 13]:
            ax.axvline(x=MONTH_ROLL + xv, color='gray', linestyle=':', linewidth=0.5)

        print(f"  {label}: max |r| = {abs(c).max().values}")
        ax.set_xlabel("target month")
        if not common_ylim:
            ax.set_ylabel("correlation")
        add_significance_marker_legend(ax, loc="lower left", sig_label=f"Significant ({100 * 0.01:1.0g}%)",
                                       nonsig_label=f"Significant ({100 * 0.05:1.0g}%)")

    if common_ylim:
        lo = min(ax.get_ylim()[0] for ax in axs)
        hi = max(ax.get_ylim()[1] for ax in axs)
        for ax in axs:
            ax.set_ylim(lo, hi)
    else:
        axs[0].set_ylim(axs[1].get_ylim())

    savefig(fig, outname, format='pdf')


fig_with_seasonality_2_lines(pairs[::2], ['GMST', 'TMST'],
                             'lag-corr-with-seasonality-2-lines.pdf', common_ylim=False)
fig_with_seasonality_2_lines(pairs[1::2], ['detrended GMST', 'detrended TMST'],
                             'lag-corr-with-seasonality-2-lines-detrended.pdf', common_ylim=True)


# %% [markdown]
# ## Fig. S5: pooled correlation and average of month-dependent correlations

# %%
def fig_with_ave_seasonality_mini(pairs, lags):
    """Point estimates only; nboot=10 because the CIs are not used."""
    fig, axs = plt.subplots(1, 2, sharex=False, sharey=False, figsize=(10, 4))
    label_here = ['GMST', 'TMST']

    for ifig, (label, x, y, color, ls, mk) in enumerate(pairs[::2]):
        ax = axs.flatten()[ifig]
        c, *_ = ac_by_month_ci(x, y, nboot=10, alpha=0.05)
        ax.plot(c.lag, c.mean('month'), color=color, label='averaged')
        c, *_ = ac_ci(x, y, dim="time", nboot=10)
        ax.plot(lags, c, 'x', color=color, linestyle=ls, lw=1, ms=4, label='pooled')
        ax.set_xlabel('lag [months]')
        ax.set_title(f'{FIG_LETTERS[ifig]}{label_here[ifig]}')

    for ifig, (label, x, y, color, ls, mk) in enumerate(pairs[1::2]):
        ax = axs.flatten()[ifig]
        c, *_ = ac_by_month_ci(x, y, nboot=10, alpha=0.05)
        ax.plot(c.lag, c.mean('month'), color=color, label='detrended averaged')
        c, *_ = ac_ci(x, y, dim="time", nboot=10)
        ax.plot(lags, c, 'x', color=color, linestyle=ls, lw=1, ms=4, label='detrended pooled')
        ax.set_xticks(np.arange(LMAX, step=3))
        ax.set_xlabel("lag [months]")

    axs[0].legend(fontsize=8)
    axs[1].legend(fontsize=8)
    fig.suptitle('Nino-3.4 lag correlation', fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'lag-corr-with-ave-seasonality-mini.pdf', format='pdf')


fig_with_ave_seasonality_mini(pairs, lags)
