"""Build one 500 hPa height record for 1940-2024.

1978-01 onward is the published ERA5 field. Before that the monthly field is not in the open
bucket, so it is rebuilt with the hypsometric equation from sea-level pressure and virtual
temperature at 1000, 850, 700 and 500 hPa, then calibrated per cell against the true field.
Kill check K1 is evaluated here (train 1979-2001, test 2002-2024), plus a seam check on 1978
and an optional comparison against independent ERA5 files for sampled early years.
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import AREA, MONTHS, NT, PROC, RAW, RESULTS, YEARS, Regridder, tindex  # noqa: E402

RD, G = 287.05, 9.80665


def hypsometric():
    ld = lambda k: np.load(PROC / f"era5_{k}.npy").astype("f8")  # noqa: E731
    tv = {L: ld(f"T{L}") * (1 + 0.608 * ld(f"Q{L}")) for L in (1000, 850, 700)}
    t500 = ld("T500")
    msl = ld("msl")
    z = tv[1000] * np.log(msl / 1.0e5)
    z += 0.5 * (tv[1000] + tv[850]) * np.log(1000 / 850)
    z += 0.5 * (tv[850] + tv[700]) * np.log(850 / 700)
    z += 0.5 * (tv[700] + t500) * np.log(700 / 500)
    return z * RD / G


def fit(zh, zt, sel):
    """Per cell: z_true = a[month] + b * z_hyps, fitted on the months in sel."""
    b = np.empty(zh.shape[1:])
    a = np.empty((12,) + zh.shape[1:])
    m = MONTHS[sel]
    x, y = zh[sel], zt[sel]
    xa, ya = x.copy(), y.copy()
    for k in range(1, 13):
        s = m == k
        xa[s] -= x[s].mean(0)
        ya[s] -= y[s].mean(0)
    b = (xa * ya).sum(0) / (xa * xa).sum(0)
    for k in range(1, 13):
        s = m == k
        a[k - 1] = y[s].mean(0) - b * x[s].mean(0)
    return a, b


def apply(zh, a, b):
    return a[MONTHS - 1] + b[None] * zh


def deseason(x, months):
    x = x.copy()
    for k in range(1, 13):
        s = months == k
        x[s] -= x[s].mean(0)
    return x


def main():
    zh = hypsometric()
    true = np.load(PROC / "era5_zg500_true.npy").astype("f8")      # 1978-01 ..
    i78 = tindex(1978, 1)
    zt = np.full_like(zh, np.nan)
    zt[i78:i78 + true.shape[0]] = true[: NT - i78]
    idx = np.arange(NT)
    train = (YEARS >= 1979) & (YEARS <= 2001)
    test = (YEARS >= 2002) & (YEARS <= 2024)

    a, b = fit(zh, zt, train)
    pred = apply(zh, a, b)
    pa, ta = deseason(pred[test], MONTHS[test]), deseason(zt[test], MONTHS[test])
    r = (pa * ta).sum(0) / np.sqrt((pa**2).sum(0) * (ta**2).sum(0))
    rmse = np.sqrt(((pred[test] - zt[test]) ** 2).mean(0))
    raw_a = deseason(zh[test], MONTHS[test])
    r_raw = (raw_a * ta).sum(0) / np.sqrt((raw_a**2).sum(0) * (ta**2).sum(0))
    res = {
        "K1_test_period": "2002-2024, calibrated on 1979-2001",
        "anomaly_corr_median": float(np.median(r)),
        "anomaly_corr_p05": float(np.percentile(r, 5)),
        "anomaly_corr_min": float(r.min()),
        "anomaly_corr_uncalibrated_median": float(np.median(r_raw)),
        "rmse_m_area_mean": float((rmse * AREA).sum() / AREA.sum()),
        "anomaly_sd_m_area_mean": float((ta.std(0) * AREA).sum() / AREA.sum()),
    }
    res["K1_pass"] = bool(res["anomaly_corr_median"] >= 0.98)

    # final calibration on all satellite-era months, then the 1978 seam (never used in fitting)
    full = (YEARS >= 1979) & (YEARS <= 2024)
    a, b = fit(zh, zt, full)
    pred = apply(zh, a, b)
    s78 = YEARS == 1978
    d78 = pred[s78] - zt[s78]
    res["seam_1978_rmse_m"] = float(np.sqrt(((d78**2).mean(0) * AREA).sum() / AREA.sum()))
    res["seam_1978_bias_m"] = float((d78.mean(0) * AREA).sum() / AREA.sum())
    clim = np.stack([zt[full & (MONTHS == k)].mean(0) for k in range(1, 13)])
    an_p = pred[s78] - clim
    an_t = zt[s78] - clim
    res["seam_1978_anomaly_pattern_corr"] = float(np.mean([
        np.corrcoef((an_p[k] * np.sqrt(AREA)).ravel(), (an_t[k] * np.sqrt(AREA)).ravel())[0, 1] for k in range(12)]))

    # independent ERA5 files (preliminary back extension) for sampled early years, if present
    chk = sorted((RAW / "e5p").glob("z500_*.npy")) if (RAW / "e5p").exists() else []
    if chk:
        pcs, rm = [], []
        for p in chk:
            y = int(p.stem.split("_")[1])
            ref = np.load(p).astype("f8")
            sel = YEARS == y
            an_p, an_r = pred[sel] - clim, ref - clim
            pcs += [np.corrcoef((an_p[k] * np.sqrt(AREA)).ravel(), (an_r[k] * np.sqrt(AREA)).ravel())[0, 1] for k in range(12)]
            rm.append(np.sqrt((((pred[sel] - ref) ** 2).mean(0) * AREA).sum() / AREA.sum()))
        # the independent files are a different ERA5 production (preliminary back extension), so
        # the gap mixes rebuild error with reanalysis uncertainty; split by hemisphere to see which
        from common import LAT
        for tag, band in (("north_of_20N", LAT >= 20), ("tropics", np.abs(LAT) < 20), ("south_of_20S", LAT <= -20)):
            cc, rr = [], []
            for p in chk:
                sel = YEARS == int(p.stem.split("_")[1])
                ref = np.load(p).astype("f8")
                w = np.sqrt(AREA[band])
                an_p, an_r = (pred[sel] - clim)[:, band], (ref - clim)[:, band]
                cc += [np.corrcoef((an_p[k] * w).ravel(), (an_r[k] * w).ravel())[0, 1] for k in range(12)]
                rr.append(np.sqrt((((pred[sel][:, band] - ref[:, band]) ** 2).mean(0) * AREA[band]).sum() / AREA[band].sum()))
            res[f"independent_{tag}"] = {"anomaly_pattern_corr": float(np.mean(cc)), "rmse_m": float(np.mean(rr))}
        res["independent_years"] = [int(p.stem.split("_")[1]) for p in chk]
        res["independent_anomaly_pattern_corr_mean"] = float(np.mean(pcs))
        res["independent_anomaly_pattern_corr_min"] = float(np.min(pcs))
        res["independent_rmse_m"] = float(np.mean(rm))

    out = np.where(idx[:, None, None] >= i78, zt, pred)
    assert np.isfinite(out).all()
    np.save(PROC / "era5_zg.npy", out.astype("f4"))
    (RESULTS / "k1_z500_rebuild.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def fetch_independent(years=(1955, 1965, 1975)):
    """Download whole-year ERA5 preliminary back-extension files (448 MB each), keep z500 only."""
    import h5py
    import requests

    d = RAW / "e5p"
    d.mkdir(exist_ok=True)
    for y in years:
        if (d / f"z500_{y}.npy").exists():
            continue
        url = ("https://osdf-director.osg-htc.org/ncar/rda/d633005/e5p.moda.an.pl/"
               f"{y}/e5p.moda.an.pl.128_129_z.ll025sc.{y}010100_{y}120100.nc")
        tmp = d / f"tmp_{y}.nc"
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(8 * 2**20):
                    f.write(chunk)
        with h5py.File(tmp, "r") as h:
            li = list(h["level"][:]).index(500)
            rg = Regridder(h["latitude"][:], h["longitude"][:])
            z = np.stack([rg(h["Z"][t, li]) for t in range(12)]) / G
        np.save(d / f"z500_{y}.npy", z.astype("f4"))
        tmp.unlink()
        print("independent", y, float(z.mean()), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "independent":
        fetch_independent()
    else:
        main()
