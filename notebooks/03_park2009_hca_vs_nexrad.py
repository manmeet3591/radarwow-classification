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
# # NEXRAD's hydrometeor classification (Park et al. 2009), checked against the operational product
#
# **Method.** `Park2009HCA`: the fuzzy-logic classifier of Park et al. (2009, Wea. Forecasting 24, 730-748,
# doi:10.1175/2008WAF2222205.1), with Tables 1-3 and the confidence vector as printed in the paper; melting layer
# from the HRRR 0 degC height (top) and 500 m below it (bottom). Not included: non-uniform beam filling terms, the
# convective/stratiform split over the volume, and the final despeckling.
#
# **Reference.** NEXRAD's own classification at 0.5 deg, the Level III product N0H, from the open archive
# (`unidata-nexrad-level3` on AWS), same volume. The operational algorithm has evolved since 2009 (an ice-crystal
# class, hail sizes, its own melting-layer detection, re-tuned membership functions), so full agreement is not
# expected; the comparison shows where our implementation of the paper and the operational system part ways.
#
# **Cases.** KTLX 5 May 2022 08:05 UTC (Oklahoma, MCS rain), KDAX 24 Oct 2021 13:01 UTC (California, atmospheric river).

# %%
# Colab: uncomment to install
# !pip install -q arm_pyart cfgrib eccodes "git+https://github.com/manmeet3591/radarwow-classification" "git+https://github.com/manmeet3591/radarwow-kdp" "git+https://github.com/manmeet3591/radarwow-verify"

# %%
import os
import warnings

warnings.filterwarnings("ignore")
import boto3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyart
from botocore import UNSIGNED
from botocore.config import Config
from IPython.display import Markdown, display
from matplotlib.colors import BoundaryNorm, ListedColormap

from radarwow.classification import PARK_CLASS_NAMES, PARK_CLASSES, Park2009HCA
from radarwow.core import nexrad_aws_files, open_volume, sweep_names
from radarwow.kdp import Vulpiani2012KDP
from radarwow.verify import hrrr_freezing_level

C = os.path.expanduser("~/.cache/radarwow")
FIG = "../docs/figures"
L3 = {10: "BS", 20: "GC/AP", 30: "CR", 40: "DS", 50: "WS", 60: "RA", 70: "HR", 80: "BD", 90: "GR", 100: "RH", 110: "RH", 120: "RH"}
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED), region_name="us-east-1")


def run(site, t):
    t = pd.Timestamp(t)
    ft, path = nexrad_aws_files(site, t, t + pd.Timedelta(minutes=5), cache_dir=f"{C}/nexrad")[0]
    v = open_volume(path, band="S")
    alt = float(v["altitude"].values)
    fz = float(hrrr_freezing_level(t.floor("h"), float(v["latitude"].values), float(v["longitude"].values), f"{C}/hrrr", 150))
    name = [n for n in sweep_names(v) if "PHIDP" in v[n].to_dataset() and abs(float(v[n]["sweep_fixed_angle"]) - 0.5) < 0.2][0]
    ds = Vulpiani2012KDP()(v[name].to_dataset(), band="S")
    ours = Park2009HCA(ml_top_m=fz, ml_bottom_m=fz - 500, radar_alt_m=alt)(ds, band="S")["HCA_CLASS"].values
    ft = pd.Timestamp(ft)
    key = s3.list_objects_v2(Bucket="unidata-nexrad-level3", Prefix=f"{site[1:]}_N0H_{ft:%Y_%m_%d_%H_%M}")["Contents"][0]["Key"]
    os.makedirs(f"{C}/level3", exist_ok=True)
    if not os.path.exists(f"{C}/level3/{key}"):
        s3.download_file("unidata-nexrad-level3", key, f"{C}/level3/{key}")
    r = pyart.io.read_nexrad_level3(f"{C}/level3/{key}")
    raw = np.ma.filled(r.fields["radar_echo_classification"]["data"].astype(float), np.nan)
    lc = np.full(raw.shape, np.nan)
    for code, c in L3.items():
        lc[raw == code] = PARK_CLASSES.index(c) + 1
    ia = np.argmin(np.abs(((ds["azimuth"].values[:, None] - r.azimuth["data"][None, :]) + 180) % 360 - 180), axis=1)
    rg = r.range["data"]
    ig = np.clip(np.round((ds["range"].values - rg[0]) / (rg[1] - rg[0])).astype(int), 0, rg.size - 1)
    ref = lc[ia[:, None], ig[None, :]]
    return dict(site=site, time=ft, fz=fz, ds=ds, ours=ours, ref=ref, rescued=v.attrs.get("radarwow_rescued_sweeps", []))


cases = [run("KTLX", "2022-05-05 08:04"), run("KDAX", "2021-10-24 13:00")]

# %% [markdown]
# ## 1. Agreement with NEXRAD's operational classification

# %%
rows, recall = [], {}
for c in cases:
    both = np.isfinite(c["ours"]) & np.isfinite(c["ref"])
    rows.append(dict(case=f"{c['site']} {c['time']:%Y-%m-%d %H:%M}", freezing_level_m=round(c["fz"]), gates=int(both.sum()),
                     agreement=np.mean(c["ours"][both] == c["ref"][both]), sweeps_rescued_by_pyart=len(c["rescued"])))
    o, f = c["ours"][both].astype(int), c["ref"][both].astype(int)
    recall[c["site"]] = {f"{k} ({PARK_CLASS_NAMES[k]})": (np.mean(o[f == i + 1] == i + 1) if (f == i + 1).sum() >= 200 else np.nan)
                         for i, k in enumerate(PARK_CLASSES)}
display(Markdown("**Gate-by-gate agreement at 0.5 deg**\n\n" + pd.DataFrame(rows).round(3).to_markdown(index=False)))
display(Markdown("**Share of each NEXRAD class that radar-wow also assigns** (blank: fewer than 200 gates)\n\n"
                 + pd.DataFrame(recall).round(2).to_markdown()))

# %%
colors = ["#969696", "#e7298a", "#3182bd", "#9ecae1", "#6baed6", "#fdae6b", "#e6550d", "#a1d99b", "#31a354", "#a50f15"]
cmap, norm = ListedColormap(colors), BoundaryNorm(np.arange(0.5, 11.5), 10)
fig, ax = plt.subplots(2, 2, figsize=(13, 12))
for k, c in enumerate(cases):
    az = np.deg2rad(c["ds"]["azimuth"].values)[:, None]
    r = c["ds"]["range"].values[None, :] / 1e3
    for j, (fld, ttl) in enumerate([(c["ours"], "radar-wow Park2009HCA"), (c["ref"], "NEXRAD Level III N0H")]):
        m = ax[k, j].pcolormesh(r * np.sin(az), r * np.cos(az), fld, cmap=cmap, norm=norm, shading="auto")
        ax[k, j].set(aspect="equal", xlim=(-200, 200), ylim=(-200, 200), title=f"{c['site']} {c['time']:%Y-%m-%d %H:%M} 0.5 deg: {ttl}")
cb = fig.colorbar(m, ax=ax, ticks=range(1, 11), shrink=0.6)
cb.ax.set_yticklabels(PARK_CLASSES)
fig.savefig(f"{FIG}/03_park2009_vs_nexrad.png", dpi=80, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Takeaways
# - **The paper's algorithm reproduces most of the operational classification**: 69 % of gates agree at KTLX and
#   88 % at KDAX. Rain (96-98 % of NEXRAD's rain gates), dry snow (79-82 %) and, at KTLX, biological echo, heavy
#   rain and graupel (55-69 %) match well.
# - **The rare classes differ**: big drops (7-11 %), wet snow (24-38 %), crystals (23-51 %), rain-hail and clutter.
#   NEXRAD's current version differs from the 2009 paper exactly there (ice-crystal class, hail sizes, melting layer
#   detected from the data rather than a model height, re-tuned functions), and ours lacks the beam-filling terms and
#   the convective/stratiform split, which in the paper decide between wet snow, graupel and big drops.
# - **A reader bug found on the way**: xradar cannot decode some NEXRAD sweeps (here the 0.5 deg surveillance sweep:
#   718 azimuths for 720 rays) and radar-wow then skipped them; such sweeps are now read with Py-ART instead
#   (`radarwow_rescued_sweeps` in the volume attributes).
