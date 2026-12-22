# The relation of ENSO with global surface temperature

Everything needed — and nothing more — to reproduce the figures of:

> Tippett, M. K., & Becker, E. J. The relation of ENSO with global surface
> temperature. *Geophysical Research Letters*, in press.
> <https://doi.org/10.1029/2026GL127265>

`make all` regenerates all 5 figures of the paper and all 10 of its Supporting
Information (20 image files), plus the values behind three statements in the
text that have no figure, from the data in `data/` alone.

## Browse the code and figures

These notebooks show the code with its figures and can be read on GitHub:

- [Tropical regions](notebooks/fig_map_of_boxes.ipynb) (Fig. S1)
- [Lag correlations with GMST and TMST](notebooks/fig_lagcorr_lines.ipynb) (Figs. 1, 2, S4, S5)
- [Lag correlation maps](notebooks/fig_lagcorr_maps.ipynb) (Figs. S2, S3)
- [ENSO composites](notebooks/fig_composites.ipynb) (Figs. 3–5, S6–S9)
- [Asymmetry of the composites](notebooks/fig_asymmetry.ipynb) (Fig. S10)
- [Values quoted in the text](notebooks/text_values.ipynb)

They are generated from `scripts/` by `make notebooks`.

## Quick start

```bash
conda env create -f environment.yml
conda activate enso-gmt-lagcorr-capsule

make -j4 all      # figures/ and values/, about a minute
make -j4 verify   # rebuild and compare with the committed outputs
make manuscript   # manuscript/manuscript.pdf (needs a LaTeX installation)
```

## Which script makes what

| Figure | File in `figures/` | Script |
|---|---|---|
| 1 | `lag-corr-without-seasonality-mini.pdf` | `fig_lagcorr_lines.py` |
| 2 | `lag-corr-with-seasonality-2-lines.pdf` | `fig_lagcorr_lines.py` |
| 3 a, c | `zonal-mean-composite-window.pdf` | `fig_composites.py` |
| 3 b, d | `mean-tropics-composite-window.pdf` | `fig_composites.py` |
| 4 | `basin-mean-tropics-composite-window.pdf` | `fig_composites.py` |
| 5 | `warm-composite-window-world-map.png`, `cool-composite-window-world-map.png` | `fig_composites.py` |
| S1 | `map-of-boxes.pdf` | `fig_map_of_boxes.py` |
| S2 | `lag-corr-maps.png` | `fig_lagcorr_maps.py` |
| S3 | `lag-corr-maps-diff.png` | `fig_lagcorr_maps.py` |
| S4 | `lag-corr-with-seasonality-2-lines-detrended.pdf` | `fig_lagcorr_lines.py` |
| S5 | `lag-corr-with-ave-seasonality-mini.pdf` | `fig_lagcorr_lines.py` |
| S6 | `zonal-mean-composite-window-nodetrend.pdf`, `mean-tropics-composite-window-nodetrend.pdf` | `fig_composites.py` |
| S7 | `basin-mean-tropics-composite-window-nodetrend.pdf` | `fig_composites.py` |
| S8 | `warm-composite-window-world-map-nodetrend.png`, `cool-composite-window-world-map-nodetrend.png` | `fig_composites.py` |
| S9 | `warm-composite-window-world-map-europe.png`, `cool-composite-window-world-map-europe.png` | `fig_composites.py` |
| S10 | `asymmetry-hovmoller.pdf` | `fig_asymmetry.py` |

`text_values.py` writes three text files to `values/`:

| File | Statement it supports |
|---|---|
| `gmst-trend-variance.txt` | A linear trend explains 53% of monthly GMST variance for 1950–1998 and 80% for 1979–2026. |
| `nino34-trends.txt` | Niño-3.4 trends are weak and not significant, and largely account for the offsets between the curves in Fig. 2. |
| `nino34-persistence.txt` | Niño-3.4 persistence changes little between February and March target months; April and May values are modestly correlated with the following winter. |

`config.py` holds paths and the analysis period; `lib.py` holds data loading,
region definitions, the ENSO years and the statistics.

## Verification

`make verify` rebuilds everything into `.verify/` and compares it with the
committed files. Text files must match exactly. Figures match if they are
identical in bytes or pixels (`EXACT`), or if fewer than 2% of pixels differ
(`WITHIN-TOL`), which allows for rendering differences between platforms.

All bootstrap and permutation tests use fixed random seeds, and the PDFs carry
no creation date, so repeated runs on one machine give identical files.

## Data

| File in `data/` | Content |
|---|---|
| `NOAAGlobalTemp_v6.1.0_gridded_s185001_e202605_c20260608T115341.nc` | [NOAAGlobalTemp v6.1.0](https://www.ncei.noaa.gov/products/land-based-station/noaa-global-temp) monthly surface temperature anomalies, 5° grid, January 1850–May 2026, as distributed by NOAA NCEI |
| `ERSSTv6.nino34-region.nc` | NOAA ERSSTv6 monthly SST, 2° grid, for the region around Niño-3.4 (6°S–6°N, 188–242°E), January 1950–May 2026. Values are unchanged from `sst.mnmean.nc` of the [NOAA PSL ERSSTv6 dataset](https://psl.noaa.gov/data/gridded/data.noaa.ersst.v6.html) (file dated 2025-01-16, downloaded 2026-11-21) |
| `shapefiles/` | [Natural Earth](https://www.naturalearthdata.com/) 1:110m coastlines, land and borders (public domain) |
| `SHA256SUMS` | Checksums: `cd data && shasum -a 256 -c SHA256SUMS` |

The warm and cool ENSO years in `lib.py` follow the NOAA Climate Prediction
Center's table of
[cold and warm episodes by season](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/oni/v6/)
(ONI version 6).
