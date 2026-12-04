"""Hydrometeor classification for the polarimetric WSR-88D (S band): Park et al. (2009).

Park, H. S., A. V. Ryzhkov, D. S. Zrnic and K.-E. Kim (2009): The hydrometeor classification algorithm for the
polarimetric WSR-88D: description and application to an MCS. Wea. Forecasting 24, 730-748,
doi:10.1175/2008WAF2222205.1. The basis of NEXRAD's operational HCA.

Ten classes: GC/AP ground clutter / anomalous propagation, BS biological scatterers, DS dry aggregated snow, WS wet
snow, CR crystals, GR graupel, BD big drops, RA light and moderate rain, HR heavy rain, RH rain-hail mixture.

Implemented as printed in the paper:
- six variables: Z, ZDR, rhoHV, LKdp = 10 log10(KDP) (or -30 for KDP <= 1e-3 deg/km), SD(Z) and SD(PhiDP)
  (RMS of residuals from 1-km and 2-km running means along the ray), Eq. (1) and section 2a;
- Z smoothed over 1 km, ZDR and rhoHV over 2 km along the ray before classification;
- trapezoidal membership functions with the parameters of Table 1 and f1-f3, g1-g2 of Eqs. (4)-(5);
- weights of Table 2; aggregation A_i = sum_j W_ij Q_j P_i(V_j) / sum_j W_ij Q_j, Eq. (3);
- confidence vector Q, Eqs. (14)-(19) with the thresholds of Eq. (25), and Eq. (23) for rhoHV < 0.8;
- classes allowed in five beam positions relative to the melting layer, Eq. (24) (applied per gate here with the
  beam centre and +-half-beamwidth heights; the paper projects the melting layer onto the base tilt);
- hard thresholds of Table 3: a class whose threshold is violated is skipped and the next-highest one taken.

Not implemented (terms left neutral, i.e. factor 1): non-uniform beam filling (gradient terms of Eqs. (10), (20),
(21), which need neighbouring elevations), the convective/stratiform split over the whole volume, and the final
despeckling. Without SNR the SNR terms are 1; without blockage the blockage term is 1.
"""

from __future__ import annotations

import numpy as np

from radarwow.core import Algorithm, Reference, register

CLASSES = ("GC/AP", "BS", "DS", "WS", "CR", "GR", "BD", "RA", "HR", "RH")
CLASS_NAMES = {"GC/AP": "ground clutter / AP", "BS": "biological scatterers", "DS": "dry aggregated snow", "WS": "wet snow",
               "CR": "crystals", "GR": "graupel", "BD": "big drops", "RA": "light / moderate rain", "HR": "heavy rain",
               "RH": "rain-hail mixture"}
VARIABLES = ("Z", "ZDR", "RHOHV", "LKDP", "SDZ", "SDPHI")

# Table 2: weights (rows: classes in CLASSES order; columns: VARIABLES order)
WEIGHTS = np.array([
    [0.2, 0.4, 1.0, 0.0, 0.6, 0.8],   # GC/AP
    [0.4, 0.6, 1.0, 0.0, 0.8, 0.8],   # BS
    [1.0, 0.8, 0.6, 0.0, 0.2, 0.2],   # DS
    [0.6, 0.8, 1.0, 0.0, 0.2, 0.2],   # WS
    [1.0, 0.6, 0.4, 0.5, 0.2, 0.2],   # CR
    [0.8, 1.0, 0.4, 0.0, 0.2, 0.2],   # GR
    [0.8, 1.0, 0.6, 0.0, 0.2, 0.2],   # BD
    [1.0, 0.8, 0.6, 0.0, 0.2, 0.2],   # RA
    [1.0, 0.8, 0.6, 1.0, 0.2, 0.2],   # HR
    [1.0, 0.8, 0.6, 1.0, 0.2, 0.2],   # RH
])


def f1(z):
    return -0.50 + 2.50e-3 * z + 7.50e-4 * z**2


def f2(z):
    return 0.68 - 4.81e-2 * z + 2.92e-3 * z**2


def f3(z):
    return 1.42 + 6.67e-2 * z + 4.85e-4 * z**2


def g1(z):
    return -44.0 + 0.8 * z


def g2(z):
    return -22.0 + 0.5 * z


def _table1(z):
    """Table 1 as {variable: [(x1, x2, x3, x4) per class]}; entries may be arrays (functions of Z)."""
    F1, F2, F3, G1, G2 = f1(z), f2(z), f3(z), g1(z), g2(z)
    return {
        "Z": [(15, 20, 70, 80), (5, 10, 20, 30), (5, 10, 35, 40), (25, 30, 40, 50), (0, 5, 20, 25),
              (25, 35, 50, 55), (20, 25, 45, 50), (5, 10, 45, 50), (40, 45, 55, 60), (45, 50, 75, 80)],
        "ZDR": [(-4, -2, 1, 2), (0, 2, 10, 12), (-0.3, 0.0, 0.3, 0.6), (0.5, 1.0, 2.0, 3.0), (0.1, 0.4, 3.0, 3.3),
                (-0.3, 0.0, F1, F1 + 0.3), (F2 - 0.3, F2, F3, F3 + 1.0), (F1 - 0.3, F1, F2, F2 + 0.5),
                (F1 - 0.3, F1, F2, F2 + 0.5), (-0.3, 0.0, F1, F1 + 0.5)],
        "RHOHV": [(0.5, 0.6, 0.9, 0.95), (0.3, 0.5, 0.8, 0.83), (0.95, 0.98, 1.00, 1.01), (0.88, 0.92, 0.95, 0.985),
                  (0.95, 0.98, 1.00, 1.01), (0.90, 0.97, 1.00, 1.01), (0.92, 0.95, 1.00, 1.01),
                  (0.95, 0.97, 1.00, 1.01), (0.92, 0.95, 1.00, 1.01), (0.85, 0.90, 1.00, 1.01)],
        "LKDP": [(-30, -25, 10, 20), (-30, -25, 10, 10), (-30, -25, 10, 20), (-30, -25, 10, 20), (-5, 0, 10, 15),
                 (-30, -25, 10, 20), (G1 - 1, G1, G2, G2 + 1), (G1 - 1, G1, G2, G2 + 1), (G1 - 1, G1, G2, G2 + 1),
                 (-10, -4, G1, G1 + 1)],
        "SDZ": [(2, 4, 10, 15), (1, 2, 4, 7)] + [(0, 0.5, 3, 6)] * 8,
        "SDPHI": [(30, 40, 50, 60), (8, 10, 40, 60)] + [(0, 1, 15, 30)] * 8,
    }


def trapezoid(x, x1, x2, x3, x4):
    """Trapezoidal membership (Fig. 1): 0 below x1, rising to 1 at x2, 1 to x3, falling to 0 at x4."""
    x = np.asarray(x, dtype=float)
    up = np.clip((x - x1) / np.maximum(np.asarray(x2) - x1, 1e-9), 0, 1)
    down = np.clip((np.asarray(x4) - x) / np.maximum(np.asarray(x4) - x3, 1e-9), 0, 1)
    return np.where(np.isfinite(x), np.minimum(up, down), 0.0)


def _running(a, n):
    """Running mean of ``a`` over ``n`` gates along the last axis, ignoring NaN (NaN where no valid gate)."""
    if n <= 1:
        return a
    v = np.isfinite(a)
    k = np.ones(n)
    num = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), -1, np.where(v, a, 0.0))
    den = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), -1, v.astype(float))
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def texture(a, n):
    """SD(X): RMS over ``n`` gates of the residuals from an ``n``-gate running mean along the ray."""
    res = a - _running(a, n)
    return np.sqrt(_running(res**2, n))


# Eq. (24): classes allowed in each beam position relative to the melting layer
ALLOWED = {
    1: ("GC/AP", "BS", "BD", "RA", "HR", "RH"),                     # whole beam below ML bottom
    2: ("GC/AP", "BS", "WS", "GR", "BD", "RA", "HR", "RH"),         # beam top in/above ML bottom, centre below it
    3: ("GC/AP", "BS", "DS", "WS", "GR", "BD", "RH"),               # beam centre within the ML
    4: ("GC/AP", "BS", "DS", "WS", "CR", "GR", "BD", "RH"),         # centre above ML top, beam bottom below it
    5: ("DS", "CR", "GR", "RH"),                                    # whole beam above ML top
}


def _gauss(x, t):
    return np.exp(-0.69 * (np.asarray(x, dtype=float) / t) ** 2)


@register
class Park2009HCA(Algorithm):
    name = "park2009_hca"
    stage = "classification"
    reference = Reference("H. S. Park, A. V. Ryzhkov, D. S. Zrnic, K.-E. Kim", 2009,
                          "The hydrometeor classification algorithm for the polarimetric WSR-88D: description and "
                          "application to an MCS", "Wea. Forecasting 24, 730-748", "10.1175/2008WAF2222205.1")
    requires = ("DBZH", "ZDR", "RHOHV", "KDP", "PHIDP")
    optional = ("VRADH", "SNRH")
    provides = ("HCA_CLASS", "HCA_AGGREGATION")
    notes = ("Tables 1-3 and Eqs. (1), (3), (14)-(19), (23)-(25) as printed; beam-filling gradient terms, convective/"
             "stratiform split and despeckling not implemented.")
    params = dict(ml_bottom_m=None, ml_top_m=None, beamwidth_deg=0.95, radar_alt_m=None, blockage_pct=None,
                  phidp_offset_deg=None)

    def run_sweep(self, ds, cfg):
        p = self.params
        if p["ml_top_m"] is None:
            raise ValueError("Park2009HCA needs ml_top_m (and ml_bottom_m; default top - 500 m), heights above sea level")
        ht = float(p["ml_top_m"])
        hb = float(p["ml_bottom_m"]) if p["ml_bottom_m"] is not None else ht - 500.0
        rng = ds["range"].values.astype(float)
        dr = float(np.median(np.diff(rng))) if rng.size > 1 else 250.0
        g = lambda km: max(1, int(round(km * 1000.0 / dr)))  # noqa: E731
        z_raw = ds["DBZH"].values.astype(float)
        z = _running(z_raw, g(1.0))
        zdr = _running(ds["ZDR"].values.astype(float), g(2.0))
        rho = _running(ds["RHOHV"].values.astype(float), g(2.0))
        kdp = ds["KDP"].values.astype(float)
        lkdp = np.where(kdp > 1e-3, 10 * np.log10(np.maximum(kdp, 1e-3)), -30.0)
        lkdp = np.where(np.isfinite(kdp), lkdp, np.nan)
        phi = ds["PHIDP"].values.astype(float)
        sdz = texture(z_raw, g(1.0))
        sdphi = texture(phi, g(2.0))
        valid = np.isfinite(z_raw)

        # confidence vector, Eqs. (14)-(19) with (25); PhiDP relative to the system offset
        off = p["phidp_offset_deg"]
        if off is None:
            off = np.nanpercentile(phi, 5) if np.isfinite(phi).any() else 0.0
        dphi = np.clip(np.nan_to_num(phi - off), 0, None)
        snr = ds["SNRH"].values.astype(float) if "SNRH" in ds else None
        alpha = np.asarray(p["blockage_pct"], dtype=float) if p["blockage_pct"] is not None else 0.0
        chi_on = np.nan_to_num(rho, nan=1.0) >= 0.8               # Eq. (23): rhoHV terms dropped where rhoHV < 0.8
        rho_term = np.where(chi_on, ((1 - np.nan_to_num(rho, nan=1.0)) / 0.2) ** 2, 0.0)

        def snr_term(thr_db):
            if snr is None:
                return 0.0
            lin = 10 ** (np.nan_to_num(snr, nan=100.0) / 10)
            return (10 ** (thr_db / 10) / np.maximum(lin, 1e-6)) ** 2

        blk = (alpha / 50.0) ** 2
        q = {
            "Z": np.exp(-0.69 * ((dphi / 250.0) ** 2 + snr_term(0.0) + blk)),
            "ZDR": np.exp(-0.69 * ((dphi / 250.0) ** 2 + rho_term + snr_term(5.0) + blk)),
            "RHOHV": np.exp(-0.69 * (rho_term + snr_term(5.0))),
            "LKDP": np.exp(-0.69 * (rho_term + snr_term(0.0))),
            "SDZ": np.exp(-0.69 * snr_term(0.0)) * np.ones_like(z_raw),
            "SDPHI": np.exp(-0.69 * snr_term(0.0)) * np.ones_like(z_raw),
        }
        vals = {"Z": z, "ZDR": zdr, "RHOHV": rho, "LKDP": lkdp, "SDZ": sdz, "SDPHI": sdphi}
        table = _table1(z)

        agg = np.zeros((len(CLASSES),) + z.shape)
        for i in range(len(CLASSES)):
            num = np.zeros(z.shape)
            den = np.zeros(z.shape)
            for j, var in enumerate(VARIABLES):
                w = WEIGHTS[i, j]
                if w == 0:
                    continue
                x = vals[var]
                have = np.isfinite(x)
                mf = trapezoid(x, *table[var][i])
                qj = np.where(have, q[var], 0.0)
                num += w * qj * mf
                den += w * qj
            agg[i] = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)

        # Eq. (24): beam position relative to the melting layer
        alt = p["radar_alt_m"]
        if alt is None:
            alt = float(ds["altitude"].values) if "altitude" in ds.coords or "altitude" in ds else 0.0
        el = ds["elevation"].values.astype(float)[:, None]
        hw = p["beamwidth_deg"] / 2.0

        def height(e):
            ke = 4.0 / 3.0 * 6371000.0
            er = np.deg2rad(e)
            return np.sqrt(rng[None, :] ** 2 + ke**2 + 2 * rng[None, :] * ke * np.sin(er)) - ke + alt

        hc, htop, hbot = height(el), height(el + hw), height(el - hw)
        cat = np.select([htop < hb, hc < hb, hc < ht, hbot < ht], [1, 2, 3, 4], default=5)
        allowed = np.zeros_like(agg, dtype=bool)
        for c, names in ALLOWED.items():
            for nme in names:
                allowed[CLASSES.index(nme)] |= cat == c

        # Table 3: hard thresholds (class suppressed where violated)
        F2 = f2(z)
        sup = {
            "BS": rho > 0.97, "DS": zdr > 2.0, "WS": (z < 20) | (zdr < 0), "CR": z > 40, "GR": (z < 10) | (z > 60),
            "BD": zdr < F2 - 0.3, "RA": z > 50, "HR": z < 30, "RH": z < 40,
        }
        if "VRADH" in ds:
            sup["GC/AP"] = np.abs(ds["VRADH"].values.astype(float)) > 1.0
        for nme, m in sup.items():
            allowed[CLASSES.index(nme)] &= ~np.nan_to_num(m, nan=False).astype(bool)

        score = np.where(allowed, agg, -1.0)
        best = np.argmax(score, axis=0)
        top = np.take_along_axis(score, best[None], 0)[0]
        cls = np.where(valid & (top > 0), best + 1.0, np.nan)
        out = ds.copy()
        out["HCA_CLASS"] = (ds["DBZH"].dims, cls, {"flag_values": list(range(1, len(CLASSES) + 1)), "flag_meanings": " ".join(CLASSES)})
        out["HCA_AGGREGATION"] = (ds["DBZH"].dims, np.where(np.isfinite(cls), top, np.nan))
        return out
