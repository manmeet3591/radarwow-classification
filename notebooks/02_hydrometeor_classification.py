# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Hydrometeor classification (Besic et al. 2016) on Finnish C-band rain
#
# **Method.** The semi-supervised classification of Besic et al. (2016, AMT, doi:10.5194/amt-9-4425-2016), used
# operationally by MeteoSwiss, through Py-ART: each gate goes to the nearest of nine class centroids in (Z, ZDR,
# KDP, rhoHV, height relative to the 0 degC level). Centroids are published for C and X band.
#
# **Case.** Anjalankoski (fianj, C band), 30 Aug 2023 14:00 UTC, the rain case of radarwow-verify notebook 06;
# KDP from radarwow-kdp (Vulpiani 2012); 0 degC level 2.9 km (as used for that case).
#
# **Check.** There is no hydrometeor truth here; the physical check is where the classes fall relative to the
# 0 degC level: rain below, wet snow at it, ice above.

# %%
# Colab: uncomment to install
# !pip install -q arm_pyart "git+https://github.com/manmeet3591/radarwow-classification" "git+https://github.com/manmeet3591/radarwow-kdp"

# %%
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.colors import BoundaryNorm, ListedColormap

from radarwow.classification import CLASS_NAMES, CLASSES, Besic2016HydroClass
from radarwow.classification.hydroclass import _beam_height_m
from radarwow.core import fmi_aws_files, open_volume, sweep_names
from radarwow.kdp import Vulpiani2012KDP

FIG = "../docs/figures"
FZ = 2900.0
files = fmi_aws_files("fianj", "2023-08-30 14:00", "2023-08-30 14:05", cache_dir=os.path.expanduser("~/.cache/radarwow/fmi"))
vol = open_volume(files[0][1])
alt = float(vol["altitude"].values)

# %%
sweeps, heights = {}, []
for n in sweep_names(vol):
    ds = vol[n].to_dataset()
    el = float(ds["sweep_fixed_angle"])
    if el > 15:
        continue
    out = Besic2016HydroClass(freezing_level_m=FZ)(Vulpiani2012KDP()(ds, band="C"), band="C")
    sweeps[el] = out
    h = _beam_height_m(out["range"].values[None, :], out["elevation"].values[:, None], alt) - FZ
    hc = out["HYDRO_CLASS"].values
    ok = np.isfinite(hc)
    heights.append(pd.DataFrame(dict(cls=hc[ok].astype(int), h_km=h[ok] / 1e3, entropy=out["HYDRO_ENTROPY"].values[ok])))
gates = pd.concat(heights, ignore_index=True)
tab = gates.groupby("cls").agg(gates=("h_km", "size"), height_above_0C_km=("h_km", "median"), share_above_0C=("h_km", lambda x: (x > 0).mean()),
                               entropy=("entropy", "median"))
tab.index = [f"{CLASSES[i - 1]} ({CLASS_NAMES[CLASSES[i - 1]]})" for i in tab.index]
display(Markdown("**Classes by height relative to the 0 degC level** (all sweeps up to 15 deg)\n\n" + tab.round(2).to_markdown()))

# %%
colors = ["#c6dbef", "#6baed6", "#a1d99b", "#fd8d3c", "#31a354", "#9e9ac8", "#fdd0a2", "#e6550d", "#a50f15"]
cmap, norm = ListedColormap(colors), BoundaryNorm(np.arange(0.5, 10.5), 9)
fig, ax = plt.subplots(1, 3, figsize=(19, 6))
for a, el in zip(ax[:2], sorted(sweeps)[1:4:2]):
    s = sweeps[el]
    az = np.deg2rad(s["azimuth"].values)[:, None]
    r = s["range"].values[None, :] / 1e3
    m = a.pcolormesh(r * np.sin(az), r * np.cos(az), s["HYDRO_CLASS"].values, cmap=cmap, norm=norm, shading="auto")
    a.set(aspect="equal", xlim=(-150, 150), ylim=(-150, 150), title=f"fianj {el:.1f} deg, 30 Aug 2023 14:00 UTC", xlabel="km", ylabel="km")
cb = fig.colorbar(m, ax=ax[:2], ticks=range(1, 10), shrink=0.8)
cb.ax.set_yticklabels(CLASSES)
bins = np.arange(-4, 6.01, 0.5)
for i, c in enumerate(CLASSES, start=1):
    hh = gates.h_km[gates.cls == i]
    if len(hh) > 50:
        ax[2].plot(np.histogram(hh, bins)[0] / len(gates), bins[:-1] + 0.25, color=colors[i - 1], lw=2.5, label=c)
ax[2].axhline(0, color="k", ls="--", lw=1)
ax[2].set(xscale="log", xlabel="share of classified gates", ylabel="height relative to 0 degC (km)", title="where each class occurs")
ax[2].legend(fontsize=8)
fig.savefig(f"{FIG}/02_hydroclass.png", dpi=90, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Takeaways
# - **The classes sit where physics puts them**: rain and light rain only below the 0 degC level, wet snow at it,
#   aggregates, crystals, rimed particles, vertical ice and graupel only above it. Crystals are highest.
# - **Caveats.** The height input decides much of this: a wrong 0 degC level moves the rain/snow boundary with it.
#   ZDR must be calibrated (TERLS, about -3.1 dB off, would be misclassified). Py-ART has no S-band centroids;
#   for NEXRAD it uses the C-band ones, so S-band classes are indicative only (NEXRAD's own HCA, Park et al. 2009,
#   is the S-band method still to add).
# - **Use in radar-wow**: a rain/ice/hail mask per gate for rate selection and for leaving non-rain out of QPE.
