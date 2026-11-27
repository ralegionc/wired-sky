"""Fetch AI emulator runs (AIMIP Phase 1, DKRZ) and physical AMIP runs (CMIP6, Pangeo),
keeping only 500 hPa height, 2 m temperature and precipitation on the 2.5 degree grid.

Cache: data/models/<model>/<member>_<var>.npz with `mean` (float32 time mean), `anom`
(float16 departures from it) and `y0` (first year; series always start in January).
"""
from __future__ import annotations

import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import MODELS, PROC, RAW, Regridder, bin_points, healpix_face_latlon  # noqa: E402

warnings.filterwarnings("ignore")
VARS = ("zg", "tas", "pr")
AIMIP = {
    "ACE2.1-ERA5": "ai-mip/Ai2/ACE2-1-ERA5/aimip/",
    "NeuralGCM": "ai-mip/Google/NeuralGCM/aimip/",
    "NeuralGCM-HRD": "ai-mip/Google/NeuralGCM-HRD/aimip/",
    "ArchesWeather": "ai-mip/ArchesWeather/ArchesWeather-V2/aimip/",
    "ArchesWeatherGen": "ai-mip/ArchesWeather/ArchesWeatherGen-V2/aimip/",
    "DLESyM": "ai-mip/DLESyM/DLESyM/aimip/",
    "cBottle-1.3": "ai-mip/NVIDIA/CMIP6/AIMIP/NVIDIA/cBottle-1-3/aimip/",
    "MD-1.5": "ai-mip/UMD-PARETO/MD-1p5/aimip/",
}
CMIP_MEMBERS = 5
CMIP_MIN_MEMBERS = 3


def out_path(model, member, var):
    d = MODELS / model
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{member}_{var}.npz"


def save(model, member, var, arr, y0):
    arr = np.asarray(arr, "f4")
    if var == "pr":
        arr = arr * 86400.0          # kg m-2 s-1 -> mm/day
    mean = arr.mean(0)
    np.savez_compressed(out_path(model, member, var), mean=mean, anom=(arr - mean).astype("f2"), y0=y0)


def load(model, member, var):
    z = np.load(out_path(model, member, var))
    return z["mean"][None] + z["anom"].astype("f4"), int(z["y0"])


# ------------------------------------------------------------------ AIMIP
def aimip_tasks():
    import s3fs

    fs = s3fs.S3FileSystem(client_kwargs={"endpoint_url": "https://s3.dkrz.cloud"}, anon=True)
    tasks = []
    for model, root in AIMIP.items():
        files = [k for k in fs.find(root) if "/Amon/" in k and re.search(r"/(zg|tas|pr)/", k)]
        best = {}
        for k in files:
            mem = re.search(r"r\d+i\d+p\d+f\d+", k).group(0)
            var = re.search(r"/Amon/(\w+)/", k).group(1)
            m = re.search(r"/(v\d{8})/", k)
            ver = m.group(1) if m else "v0"
            if (mem, var) not in best or ver > best[(mem, var)][0]:
                best[(mem, var)] = (ver, k)
        for (mem, var), (ver, k) in sorted(best.items()):
            if not out_path(model, mem, var).exists():
                tasks.append(("aimip", model, mem, var, k))
    return tasks


_ORIENT = {}


def _orient(x, k):
    if k & 4:
        x = np.swapaxes(x, -1, -2)
    if k & 2:
        x = x[..., ::-1, :]
    if k & 1:
        x = x[..., ::-1]
    return x


def _healpix_faces_to_grid(a, var):
    """a (nt, 12, n, n). The face orientation convention is not written in the file, so all 8
    orientations are tried and the one that best matches the ERA5 climatology is kept."""
    n = a.shape[-1]
    lat, lon = healpix_face_latlon(n)
    if "k" not in _ORIENT:
        ref_name = {"tas": "era5_t2m.npy", "zg": "era5_zg500_true.npy", "pr": "era5_pr.npy"}[var]
        ref = np.load(PROC / ref_name, mmap_mode="r")
        ref = np.asarray(ref[-432:]).mean(0)
        m = a.mean(0)
        scores = []
        for k in range(8):
            g = bin_points(lat.ravel(), lon.ravel(), _orient(m, k).reshape(-1))
            scores.append(float(np.corrcoef(g.ravel(), ref.ravel())[0, 1]))
        _ORIENT["k"] = int(np.argmax(scores))
        _ORIENT["scores"] = scores
    b = _orient(a, _ORIENT["k"])
    return bin_points(lat.ravel(), lon.ravel(), b.reshape(b.shape[0], -1))


def fetch_aimip(model, member, var, key):
    import fsspec
    import xarray as xr

    url = "https://s3.dkrz.cloud/" + key
    note = ""
    with fsspec.open(url, "rb", block_size=4 * 2**20, cache_type="readahead") as f:
        ds = xr.open_dataset(f, engine="h5netcdf", decode_times=True, use_cftime=True)
        da = ds[var]
        if "plev" in da.dims:
            da = da.sel(plev=50000.0, method="nearest") if da.sizes["plev"] > 1 else da.isel(plev=0)
            note = f"plev={float(da['plev']):.0f}" if "plev" in da.coords else "plev=?"
        elif var == "zg":
            note = "no plev dim; attrs=" + str({k: str(v)[:40] for k, v in da.attrs.items() if k in ("long_name", "standard_name", "comment")})
        tt = ds["time"].values
        yr = np.array([t.year for t in tt])
        mo = np.array([t.month for t in tt])
        keep = (yr >= 1979) & (yr <= 2024)
        da = da.isel(time=np.where(keep)[0])
        yr, mo = yr[keep], mo[keep]
        assert mo[0] == 1 and yr[0] == 1979 and np.all(np.diff(yr * 12 + mo) == 1), ("time axis", yr[:3], mo[:3])
        if "face" in da.dims:                                   # DLESyM
            a = da.transpose("time", "face", "height", "width").values
            out = _healpix_faces_to_grid(a, var)
            note += f" healpix orientation {_ORIENT['k']} scores {np.round(_ORIENT['scores'], 3).tolist()}"
        elif "latitude" in ds and "lat" not in da.dims:         # cBottle
            other = [d for d in da.dims if d != "time"][0]
            a = da.transpose("time", other).values
            out = bin_points(ds["latitude"].values, ds["longitude"].values, a)
        else:
            a = da.transpose("time", "lat", "lon").values
            out = Regridder(ds["lat"].values, ds["lon"].values)(a)
    if var == "zg" and out.mean() > 20000:       # geopotential rather than height
        out = out / 9.80665
        note += " (divided by g)"
    assert np.isfinite(out).all(), "NaN after regrid"
    save(model, member, var, out, 1979)
    return f"{model} {member} {var} n={out.shape[0]} mean={out.mean():.5g} {note}"


# ------------------------------------------------------------------ CMIP6 AMIP
def cmip_tasks():
    import pandas as pd

    cat = pd.read_csv(RAW / "cmip6_amip_catalog.csv")
    g = cat.groupby(["source_id", "member_id"]).variable_id.nunique()
    full = g[g == 3].reset_index()
    tasks = []
    for model, sub in full.groupby("source_id"):
        fam = {}
        for m in sorted(sub.member_id, key=lambda m: [int(x) for x in re.findall(r"\d+", m)]):
            fam.setdefault(re.sub(r"^r\d+", "", m), []).append(m)
        mem = max(fam.values(), key=len)[:CMIP_MEMBERS]     # one physics/forcing family
        if len(mem) < CMIP_MIN_MEMBERS:
            continue
        for m in mem:
            for var in VARS:
                row = cat[(cat.source_id == model) & (cat.member_id == m) & (cat.variable_id == var)]
                row = row.sort_values("version").iloc[-1]
                if not out_path(model, m, var).exists():
                    tasks.append(("cmip", model, m, var, row.zstore))
    return tasks


def fetch_cmip(model, member, var, zstore):
    import xarray as xr

    ds = xr.open_zarr(zstore, storage_options={"token": "anon"}, consolidated=True, use_cftime=True)
    da = ds[var]
    yr = ds["time"].dt.year.values
    mo = ds["time"].dt.month.values
    keep = np.where((yr >= 1979) & (yr <= 2014))[0]
    assert keep.size == 432 and mo[keep[0]] == 1, ("time axis", keep.size)
    da = da.isel(time=keep)
    if "plev" in da.dims:
        da = da.sel(plev=50000.0, method="nearest")
    latn = "lat" if "lat" in da.dims else "latitude"
    lonn = "lon" if "lon" in da.dims else "longitude"
    rg = Regridder(ds[latn].values, ds[lonn].values)
    out = np.empty((432, 72, 144), "f4")
    for i in range(0, 432, 48):
        out[i:i + 48] = rg(da.isel(time=slice(i, i + 48)).transpose("time", latn, lonn).values)
    assert np.isfinite(out).all(), "NaN after regrid"
    save(model, member, var, out, 1979)
    return f"{model} {member} {var} mean={out.mean():.5g}"


def run(task):
    kind, model, member, var, key = task
    err = ""
    for attempt in range(3):
        try:
            return (fetch_aimip if kind == "aimip" else fetch_cmip)(model, member, var, key)
        except AssertionError as e:
            return f"SKIP {model} {member} {var}: {e}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(5)
    return f"FAIL {model} {member} {var}: {err[:300]}"


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    tasks = []
    if which in ("aimip", "all"):
        tasks += aimip_tasks()
    if which in ("cmip", "all"):
        tasks += cmip_tasks()
    if only and only != "-":
        tasks = [t for t in tasks if only in t[1]]
    if len(sys.argv) > 3:
        tasks = tasks[: int(sys.argv[3])]
    print(len(tasks), "tasks", flush=True)
    t0 = time.time()
    workers = int(os.environ.get("WORKERS", 8))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            print(f"[{n}/{len(tasks)} {time.time() - t0:.0f}s] {fu.result()}", flush=True)
    print("done", flush=True)
    os._exit(0)
