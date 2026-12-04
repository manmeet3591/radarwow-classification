import numpy as np
import xarray as xr

from radarwow.classification import PARK_CLASSES, Park2009HCA
from radarwow.classification.park2009 import f1, f2, trapezoid


def test_trapezoid_and_table_functions():
    assert trapezoid(5.0, 0, 10, 20, 30) == 0.5 and trapezoid(15.0, 0, 10, 20, 30) == 1.0 and trapezoid(35.0, 0, 10, 20, 30) == 0.0
    assert abs(f1(40.0) - (-0.5 + 0.1 + 1.2)) < 1e-9 and abs(f2(40.0) - (0.68 - 1.924 + 4.672)) < 1e-9  # Eq. (4)


def _sweep(el, z, zdr, rho, kdp):
    az, rng = np.arange(0.5, 360, 1.0), np.arange(250, 60000, 250.0)
    f = lambda v: np.full((az.size, rng.size), v, dtype=float)  # noqa: E731
    return xr.Dataset({"DBZH": (("azimuth", "range"), f(z)), "ZDR": (("azimuth", "range"), f(zdr)), "RHOHV": (("azimuth", "range"), f(rho)),
                       "KDP": (("azimuth", "range"), f(kdp)), "PHIDP": (("azimuth", "range"), f(20.0))},
                      coords={"azimuth": az, "range": rng, "elevation": ("azimuth", np.full(az.size, el)), "altitude": 0.0})


def _cls(out):
    return PARK_CLASSES[int(np.nanmedian(out["HCA_CLASS"].values)) - 1]


def test_rain_below_and_dry_snow_above_the_melting_layer():
    assert _cls(Park2009HCA(ml_top_m=5000.0)(_sweep(0.5, 35.0, 1.2, 0.99, 0.3), band="S")) == "RA"
    assert _cls(Park2009HCA(ml_top_m=300.0)(_sweep(15.0, 25.0, 0.2, 0.99, 0.05), band="S")) == "DS"


def test_hard_threshold_suppresses_rain_hail_below_40_dbz():
    out = Park2009HCA(ml_top_m=5000.0)(_sweep(0.5, 35.0, 1.2, 0.99, 0.3), band="S")
    assert not (out["HCA_CLASS"].values == PARK_CLASSES.index("RH") + 1).any()
