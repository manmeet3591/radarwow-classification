import numpy as np
import pytest
import xarray as xr

pytest.importorskip("pyart")
from radarwow.classification import CLASSES, Besic2016HydroClass  # noqa: E402


def _sweep(el_deg, z, zdr, kdp, rho):
    az, rng = np.arange(0.5, 360, 1.0), np.arange(500, 60000, 1000.0)
    f = lambda v: np.full((az.size, rng.size), v, dtype=float)  # noqa: E731
    return xr.Dataset({"DBZH": (("azimuth", "range"), f(z)), "ZDR": (("azimuth", "range"), f(zdr)),
                       "KDP": (("azimuth", "range"), f(kdp)), "RHOHV": (("azimuth", "range"), f(rho))},
                      coords={"azimuth": az, "range": rng, "elevation": ("azimuth", np.full(az.size, el_deg)), "altitude": 0.0})


def test_rain_below_and_snow_above_the_freezing_level():
    rain = Besic2016HydroClass(freezing_level_m=4000.0)(_sweep(0.5, 40.0, 1.5, 0.5, 0.99), band="C")
    snow = Besic2016HydroClass(freezing_level_m=500.0)(_sweep(10.0, 22.0, 0.3, 0.05, 0.99), band="C")
    rc = CLASSES[int(np.nanmedian(rain["HYDRO_CLASS"].values)) - 1]
    sc = CLASSES[int(np.nanmedian(snow["HYDRO_CLASS"].values)) - 1]
    assert rc in ("RN", "LR") and sc in ("AG", "CR", "RP")
