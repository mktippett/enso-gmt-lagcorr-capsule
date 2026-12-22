# %% [markdown]
# # Tropical regions used in the composite analysis
#
# Fig. S1: `figures/map-of-boxes.pdf`

# %%
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter

from lib import BASINS, TLAT, draw_lonlat_box, plt, savefig

# %%
fig = plt.figure(figsize=(12, 3.2), constrained_layout=True)

map_crs = ccrs.PlateCarree(central_longitude=180)  # display projection
data_crs = ccrs.PlateCarree()                      # geographic lon/lat

ax_map = fig.add_subplot(1, 1, 1, projection=map_crs)
ax_map.set_extent([0, 360, -32.5, 32.5], crs=data_crs)

ax_map.add_feature(cfeature.LAND, zorder=0)
ax_map.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=1)
ax_map.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=1)

ax_map.set_xticks(np.arange(30, 360 + 25, 30), crs=data_crs)
ax_map.set_yticks(np.arange(-30, 40, 10), crs=data_crs)
ax_map.xaxis.set_major_formatter(LongitudeFormatter())
ax_map.yaxis.set_major_formatter(LatitudeFormatter())

for key, basin in BASINS.items():
    if key == "tropics":
        continue
    lon_lo, lon_hi = basin['lon']
    # Boxes are drawn 0.5° inside the basin bounds.
    draw_lonlat_box(ax_map, lon1=lon_lo + 0.5, lon2=lon_hi - 0.5,
                    lat1=-TLAT, lat2=TLAT,
                    color=basin['color'], lw=2, label=basin['label'])

plt.legend(ncols=6, loc='upper center', fontsize=8)
savefig(fig, 'map-of-boxes.pdf', format='pdf')
