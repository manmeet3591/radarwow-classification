"""Hydrometeor classification: the semi-supervised method of Besic et al. (2016), through Py-ART.

Besic, N., Figueras i Ventura, J., Grazioli, J., Gabella, M., Germann, U. and Berne, A. (2016): Hydrometeor
classification through statistical clustering of polarimetric radar measurements: a semi-supervised approach.
Atmos. Meas. Tech. 9, 4425-4445, doi:10.5194/amt-9-4425-2016. Used operationally by MeteoSwiss.

Nine classes: AG aggregates, CR ice crystals, LR light rain, RP rimed particles, RN rain, VI vertically aligned
ice, WS wet snow, MH melting hail, IH/HDG ice hail / high-density graupel. Each gate goes to the nearest class
centroid in (Z, ZDR, KDP, rhoHV, height relative to the 0 degC level), with the published centroids for C and X
band; Py-ART has none for S band and uses the C-band ones there (radar-wow flags this in the output attributes).
The entropy (0 = certain, 1 = no preference) says how clearly a gate belongs to its class. Output codes 1-9 follow
the order of ``CLASSES`` (checked on Finnish C-band data: ice classes all above the 0 degC level, rain classes all
below, wet snow at it).

Inputs the chain already has: DBZH, ZDR (calibrated: an offset shifts the classes), KDP (radarwow-kdp), RHOHV, and
the freezing level (model or melting layer). Gates are classified only where all four moments are valid.
"""

from __future__ import annotations

import numpy as np

from radarwow.core import Algorithm, Reference, register

CLASSES = ("AG", "CR", "LR", "RP", "RN", "VI", "WS", "MH", "IH/HDG")
CLASS_NAMES = {"AG": "aggregates", "CR": "ice crystals", "LR": "light rain", "RP": "rimed particles", "RN": "rain",
               "VI": "vertically aligned ice", "WS": "wet snow", "MH": "melting hail", "IH/HDG": "ice hail / graupel"}
_FREQ_HZ = {"S": 2.8e9, "C": 5.6e9, "X": 9.4e9}


def _beam_height_m(rng_m, el_deg, alt_m):
    ke = 4.0 / 3.0 * 6371000.0
    el = np.deg2rad(el_deg)
    return np.sqrt(rng_m**2 + ke**2 + 2 * rng_m * ke * np.sin(el)) - ke + alt_m


@register
class Besic2016HydroClass(Algorithm):
    name = "besic2016_hydroclass"
    stage = "classification"
    reference = Reference("N. Besic, J. Figueras i Ventura, J. Grazioli, M. Gabella, U. Germann, A. Berne", 2016,
                          "Hydrometeor classification through statistical clustering of polarimetric radar measurements: "
                          "a semi-supervised approach", "Atmos. Meas. Tech. 9, 4425-4445", "10.5194/amt-9-4425-2016")
    requires = ("DBZH", "ZDR", "KDP", "RHOHV")
    provides = ("HYDRO_CLASS", "HYDRO_ENTROPY")
    notes = "Wraps pyart.retrieve.hydroclass_semisupervised; centroids exist for C and X band only (S uses C)."
    params = dict(freezing_level_m=None, radar_alt_m=None)

    def run_sweep(self, ds, cfg):
        import pyart

        p = self.params
        if p["freezing_level_m"] is None:
            raise ValueError("Besic2016HydroClass needs freezing_level_m (height of the 0 degC level above sea level)")
        band = getattr(cfg, "name", None) or getattr(cfg, "band", None) or "C"
        band = str(band)[0].upper() if str(band)[0].upper() in _FREQ_HZ else "C"
        z = ds["DBZH"].values
        nray, ngate = z.shape
        radar = pyart.testing.make_empty_ppi_radar(ngate, nray, 1)
        radar.range["data"] = ds["range"].values.astype("float64")
        radar.azimuth["data"] = ds["azimuth"].values.astype("float64")
        el = ds["elevation"].values.astype("float64") if "elevation" in ds.coords or "elevation" in ds else np.full(nray, 0.5)
        radar.elevation["data"] = np.broadcast_to(el, (nray,)).astype("float64")
        alt = p["radar_alt_m"]
        if alt is None:
            alt = float(ds["altitude"].values) if "altitude" in ds.coords or "altitude" in ds else 0.0
        radar.altitude["data"] = np.array([alt])
        radar.instrument_parameters = {"frequency": {"data": np.array([_FREQ_HZ[band]])}}
        relh = _beam_height_m(radar.range["data"][None, :], radar.elevation["data"][:, None], alt) - float(p["freezing_level_m"])
        valid = np.isfinite(z)
        for m in ("ZDR", "KDP", "RHOHV"):
            valid &= np.isfinite(ds[m].values)
        names = {"DBZH": "reflectivity", "ZDR": "differential_reflectivity", "KDP": "specific_differential_phase",
                 "RHOHV": "cross_correlation_ratio"}
        for m, f in names.items():
            radar.add_field(pyart.config.get_field_name(f), {"data": np.ma.masked_array(ds[m].values, ~valid)}, replace_existing=True)
        radar.add_field("height_over_iso0", {"data": np.ma.masked_array(relh, ~valid)}, replace_existing=True)
        out_f = pyart.retrieve.hydroclass_semisupervised(radar, temp_ref="height_over_iso0", iso0_field="height_over_iso0",
                                                         compute_entropy=True, vectorize=True)
        hc = np.ma.filled(out_f["hydro"]["data"].astype("float64"), np.nan)
        ent = np.ma.filled(out_f["entropy"]["data"].astype("float64"), np.nan) if "entropy" in out_f else np.full(hc.shape, np.nan)
        hc[~valid] = np.nan
        ent[~valid] = np.nan
        out = ds.copy()
        out["HYDRO_CLASS"] = (ds["DBZH"].dims, hc, {"flag_values": list(range(1, len(CLASSES) + 1)), "flag_meanings": " ".join(CLASSES),
                                                     "centroids_band": band if band in ("C", "X") else "C (S-band data)"})
        out["HYDRO_ENTROPY"] = (ds["DBZH"].dims, ent)
        return out
