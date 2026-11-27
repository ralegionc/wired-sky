"""Shared paths, the 2.5 degree analysis grid, regridding and anomaly helpers."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "proc"
MODELS = DATA / "models"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
DOCS = ROOT / "docs"
for _p in (RAW, PROC, MODELS, RESULTS, FIGS, DOCS / "data"):
    _p.mkdir(parents=True, exist_ok=True)

# keep every cache on D: (never the user profile on C:)
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache" / "numba"))

DKRZ = "https://s3.dkrz.cloud/ai-mip/"

# ---------------------------------------------------------------- grid
DLAT = DLON = 2.5
LAT = np.arange(-90 + DLAT / 2, 90, DLAT)          # 72 cell centres, south to north
LON = np.arange(DLON / 2, 360, DLON)               # 144 cell centres, 0..360
NLAT, NLON = LAT.size, LON.size
LAT_B = np.arange(-90, 90 + 1e-9, DLAT)
LON_B = np.arange(0, 360 + 1e-9, DLON)
AREA = np.repeat(np.cos(np.deg2rad(LAT))[:, None], NLON, axis=1)   # relative cell area

# monthly time axis used everywhere: 1940-01 .. 2024-12
Y0, Y1 = 1940, 2024
NT = (Y1 - Y0 + 1) * 12
YEARS = Y0 + np.arange(NT) // 12
MONTHS = 1 + np.arange(NT) % 12
TIME = YEARS + (MONTHS - 0.5) / 12.0


def tindex(year: int, month: int) -> int:
    return (year - Y0) * 12 + (month - 1)


# ---------------------------------------------------------------- regridding
def _bounds_from_centres(c: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    c = np.asarray(c, dtype="f8")
    mid = 0.5 * (c[1:] + c[:-1])
    first = c[0] - (mid[0] - c[0])
    last = c[-1] + (c[-1] - mid[-1])
    b = np.concatenate([[first], mid, [last]])
    if lo is not None:
        b = np.clip(b, lo, hi)
    return b


def lat_weights(src_lat: np.ndarray, dst_b: np.ndarray = LAT_B) -> np.ndarray:
    """Conservative overlap weights (n_dst, n_src) in sin(latitude)."""
    src_lat = np.asarray(src_lat, dtype="f8")
    order = np.argsort(src_lat)
    sb = _bounds_from_centres(src_lat[order], -90.0, 90.0)
    s = np.sin(np.deg2rad(sb))
    d = np.sin(np.deg2rad(dst_b))
    lo = np.maximum(d[:-1, None], s[None, :-1])
    hi = np.minimum(d[1:, None], s[None, 1:])
    w_sorted = np.clip(hi - lo, 0, None)
    w = np.zeros_like(w_sorted)
    w[:, order] = w_sorted
    return w


def lon_weights(src_lon: np.ndarray, dst_b: np.ndarray = LON_B) -> np.ndarray:
    """Conservative overlap weights (n_dst, n_src) in longitude, periodic."""
    src_lon = np.mod(np.asarray(src_lon, dtype="f8"), 360.0)
    order = np.argsort(src_lon)
    c = src_lon[order]
    mid = 0.5 * (c[1:] + c[:-1])
    wrap = 0.5 * (c[-1] + c[0] + 360.0)
    sb_lo = np.concatenate([[wrap - 360.0], mid])
    sb_hi = np.concatenate([mid, [wrap]])
    w_sorted = np.zeros((dst_b.size - 1, c.size))
    for shift in (-360.0, 0.0, 360.0):
        lo = np.maximum(dst_b[:-1, None], sb_lo[None, :] + shift)
        hi = np.minimum(dst_b[1:, None], sb_hi[None, :] + shift)
        w_sorted += np.clip(hi - lo, 0, None)
    w = np.zeros_like(w_sorted)
    w[:, order] = w_sorted
    return w


class Regridder:
    """Separable conservative regridder from a regular lat/lon grid to the 2.5 degree grid."""

    def __init__(self, src_lat, src_lon, min_valid: float = 0.5):
        self.wlat = lat_weights(src_lat)
        self.wlon = lon_weights(src_lon)
        self.min_valid = min_valid
        self.norm = self.wlat.sum(1)[:, None] * self.wlon.sum(1)[None, :]

    def __call__(self, field: np.ndarray) -> np.ndarray:
        """field (..., nlat_src, nlon_src), NaN = missing. Returns (..., 72, 144) float32."""
        f = np.asarray(field, dtype="f8")
        ok = np.isfinite(f)
        num = np.einsum("ij,...jk,lk->...il", self.wlat, np.where(ok, f, 0.0), self.wlon, optimize=True)
        if ok.all():
            return (num / self.norm).astype("f4")
        den = np.einsum("ij,...jk,lk->...il", self.wlat, ok.astype("f8"), self.wlon, optimize=True)
        out = np.where(den >= self.min_valid * self.norm, num / np.maximum(den, 1e-30), np.nan)
        return out.astype("f4")


def bin_points(lat, lon, values, min_count: int = 1) -> np.ndarray:
    """Average scattered cells (for example HEALPix) into the 2.5 degree boxes. values (..., npts)."""
    i = np.clip(((np.asarray(lat) + 90) / DLAT).astype(int), 0, NLAT - 1)
    j = np.clip((np.mod(np.asarray(lon), 360) / DLON).astype(int), 0, NLON - 1)
    flat = i * NLON + j
    cnt = np.bincount(flat, minlength=NLAT * NLON).astype("f8")
    v = np.asarray(values, dtype="f8")
    lead = v.shape[:-1]
    v2 = v.reshape(-1, v.shape[-1])
    out = np.empty((v2.shape[0], NLAT * NLON))
    for k in range(v2.shape[0]):
        out[k] = np.bincount(flat, weights=v2[k], minlength=NLAT * NLON)
    out = np.where(cnt >= min_count, out / np.maximum(cnt, 1), np.nan)
    out = out.reshape(*lead, NLAT, NLON)
    # empty boxes (near the poles): fill from the zonal mean of that row, else nearest filled row
    if np.isnan(out).any():
        rowmean = np.nanmean(out, axis=-1, keepdims=True)
        out = np.where(np.isnan(out), rowmean, out)
        for r in range(NLAT):
            if np.isnan(out[..., r, :]).any():
                src = r + 1 if r < NLAT // 2 else r - 1
                out[..., r, :] = np.where(np.isnan(out[..., r, :]), out[..., src, :], out[..., r, :])
    return out.astype("f4")


# ---------------------------------------------------------------- anomalies
def anomalies(x: np.ndarray, months: np.ndarray, years: np.ndarray, order: int = 2) -> np.ndarray:
    """Remove, per cell and per calendar month, a polynomial trend of the given order
    (order 0 = plain climatology). x is (nt, ...). NaN cells stay NaN."""
    x = np.asarray(x, dtype="f8")
    out = np.full_like(x, np.nan)
    flat = x.reshape(x.shape[0], -1)
    oflat = out.reshape(x.shape[0], -1)
    for m in range(1, 13):
        sel = np.where(months == m)[0]
        if sel.size == 0:
            continue
        t = years[sel].astype("f8")
        t = (t - t.mean()) / max(np.ptp(t), 1.0)
        A = np.vander(t, order + 1)
        y = flat[sel]
        good = np.isfinite(y).all(0)
        coef, *_ = np.linalg.lstsq(A, y[:, good], rcond=None)
        res = np.full_like(y, np.nan)
        res[:, good] = y[:, good] - A @ coef
        oflat[sel] = res
    return out


def standardize_by_month(x: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Unit variance per calendar month (removes the seasonal cycle of variance). x is (nt, n)."""
    x = np.asarray(x, dtype="f8").copy()
    for m in range(1, 13):
        sel = months == m
        if sel.any():
            mu = np.nanmean(x[sel], axis=0)
            sd = np.nanstd(x[sel], axis=0)
            x[sel] = (x[sel] - mu) / np.where(sd > 0, sd, 1.0)
    return x


# ---------------------------------------------------------------- HEALPix (nested faces)
_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7])


def healpix_face_latlon(nside: int):
    """Latitude and longitude (degrees) of pixel centres, arrays (12, nside, nside) indexed
    [face, iy, ix] in the standard HEALPix nested face convention."""
    f = np.arange(12)[:, None, None]
    iy = np.arange(nside)[None, :, None]
    ix = np.arange(nside)[None, None, :]
    jr = _JRLL[f] * nside - ix - iy - 1
    north = jr < nside
    south = jr > 3 * nside
    nr = np.where(north, jr, np.where(south, 4 * nside - jr, nside))
    z = np.where(north, 1 - nr**2 / (3.0 * nside**2),
                 np.where(south, nr**2 / (3.0 * nside**2) - 1, (2 * nside - jr) * 2.0 / (3 * nside)))
    kshift = np.where(north | south, 0, (jr - nside) & 1)
    jp = (_JPLL[f] * nr + ix - iy + 1 + kshift) // 2
    jp = np.where(jp > 4 * nr, jp - 4 * nr, jp)
    jp = np.where(jp < 1, jp + 4 * nr, jp)
    phi = (jp - (kshift + 1) * 0.5) * (np.pi / 2) / nr
    return np.rad2deg(np.arcsin(z)), np.mod(np.rad2deg(phi), 360.0)


def great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
