"""Read ERA5 monthly means 1940-2024 lazily from the public AIMIP bucket at DKRZ and
coarsen them to the 2.5 degree grid on the fly. Nothing but the coarsened arrays is stored.

Outputs (data/proc): era5_{sst,t2m,pr,msl}.npy, era5_T{1000,850,700,500}.npy,
era5_Q{1000,850,700}.npy and era5_zg500_true.npy (1978-01 onward, from the 1 degree file).
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import DKRZ, NT, PROC, Regridder  # noqa: E402

MON = DKRZ + "ERA5/mon/"
JOBS = {
    # key: (file, variable, level in Pa or None)
    "sst": ("ERA5_sea_surface_temperature_mon_full_sfc_1940-2024.nc", "SSTK", None),
    "t2m": ("ERA5_2m_temperature_mon_full_sfc_1940-2024.nc", None, None),
    "pr": ("ERA5_total_precipitation_mon_full_sfc_1940-2024.nc", "TP", None),
    "msl": ("ERA5_mean_sea_level_pressure_mon_full_sfc_1940-2024.nc", None, None),
}
for lev in (1000, 850, 700, 500):
    JOBS[f"T{lev}"] = ("ERA5_temperature_mon_full_plev8_1940-2024.nc", "T", lev * 100.0)
for lev in (1000, 850, 700):
    JOBS[f"Q{lev}"] = ("ERA5_specific_humidity_mon_full_plev8_1940-2024.nc", "Q", lev * 100.0)

BLOCK = 60  # months per task


def _open(url):
    import fsspec
    import h5py

    f = fsspec.open(url, "rb", block_size=4 * 2**20, cache_type="readahead").open()
    return f, h5py.File(f, "r")


def work(key: str, t0: int, t1: int):
    fn, var, lev = JOBS[key]
    for attempt in range(4):
        try:
            f, h = _open(MON + fn)
            if var is None:
                var = [k for k in h.keys() if h[k].ndim == 3][0]
            v = h[var]
            rg = Regridder(h["lat"][:], h["lon"][:])
            li = None if lev is None else int(np.argmin(np.abs(h["plev"][:] - lev)))
            fill = v.attrs.get("_FillValue", None)
            out = np.empty((t1 - t0, 72, 144), "f4")
            for t in range(t0, t1):
                a = v[t] if li is None else v[t, li]
                a = a.astype("f8")
                if fill is not None:
                    a[a < -1e30] = np.nan
                a[~np.isfinite(a)] = np.nan
                out[t - t0] = rg(a)
            h.close()
            f.close()
            return key, t0, t1, out
        except Exception as e:  # network hiccup: retry
            err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{key} {t0}-{t1}: {err}")


def fetch_true_zg500():
    """500 hPa geopotential height from the 1 degree ERA5 reference file (1978-01 .. 2024-12)."""
    url = DKRZ + "ERA5/mon_1deg/native6_ERA5_an_v1_Amon_zg_1978-2024.nc"
    f, h = _open(url)
    v = h["zg"]
    li = int(np.argmin(np.abs(h["plev"][:] - 50000.0)))
    rg = Regridder(h["lat"][:], h["lon"][:])
    out = np.empty((v.shape[0], 72, 144), "f4")
    for t in range(v.shape[0]):
        out[t] = rg(v[t, li])
    h.close()
    f.close()
    return out


def main(keys):
    todo = [k for k in keys if not (PROC / f"era5_{k}.npy").exists()]
    print("to fetch:", todo, flush=True)
    tasks = [(k, t0, min(t0 + BLOCK, NT)) for k in todo for t0 in range(0, NT, BLOCK)]
    bufs = {k: np.full((NT, 72, 144), np.nan, "f4") for k in todo}
    left = {k: sum(1 for t in tasks if t[0] == k) for k in todo}
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(work, *t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            k, t0, t1, out = fu.result()
            bufs[k][t0:t1] = out
            left[k] -= 1
            if left[k] == 0:
                np.save(PROC / f"era5_{k}.npy", bufs[k])
                print(f"saved {k}  mean={np.nanmean(bufs[k]):.5g}  nan={np.isnan(bufs[k]).mean():.3f}", flush=True)
            if n % 20 == 0:
                print(f"  {n}/{len(tasks)} blocks, {time.time() - t_start:.0f}s", flush=True)
    if not (PROC / "era5_zg500_true.npy").exists():
        z = fetch_true_zg500()
        np.save(PROC / "era5_zg500_true.npy", z)
        print("saved zg500_true", z.shape, float(z.mean()), flush=True)
    print("done", round(time.time() - t_start), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(JOBS))
