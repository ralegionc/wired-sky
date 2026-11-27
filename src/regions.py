"""Region definitions on the ERA5 record.

Decomposition A: PCA then varimax rotation, per variable.
Decomposition B: k-means regions (cells grouped by how they vary), regional means.

Both are stored as linear projections, so the same definition can be applied to any model:
    series = (anomaly[:, mask] / scale) @ W / norm
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import (AREA, LAT, LON, MONTHS, NT, PROC, RESULTS, YEARS, anomalies,  # noqa: E402
                    great_circle_km)

VARS = ("sst", "zg", "t2m", "pr")
NCOMP = {"sst": 12, "zg": 14, "t2m": 10, "pr": 8}
STANDARDISE = {"sst": False, "zg": False, "t2m": True, "pr": True}
LONG = {"sst": "sea surface temperature", "zg": "500 hPa height", "t2m": "land temperature", "pr": "precipitation"}
LAT2, LON2 = np.meshgrid(LAT, LON, indexing="ij")


def era5_raw(var):
    x = np.load(PROC / f"era5_{var}.npy")
    if var == "pr":
        x = x * 1000.0            # m/day -> mm/day
    return x


def domains():
    sst = np.load(PROC / "era5_sst.npy")
    ocean = np.isfinite(sst).all(0)
    icefree = ocean & (np.nanmin(np.where(np.isfinite(sst), sst, np.inf), 0) > 271.6)
    land = np.isnan(sst).all(0)
    return {
        "sst": icefree & (LAT2 >= -60) & (LAT2 <= 65),
        "zg": np.ones_like(ocean),
        "t2m": land & (LAT2 >= -60) & (LAT2 <= 75),
        "pr": (LAT2 >= -50) & (LAT2 <= 60),
    }


def varimax(L, tol=1e-9, max_iter=1000):
    p, k = L.shape
    R = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr**3 - Lr * (Lr**2).sum(0) / p))
        R = u @ vt
        d_new = s.sum()
        if d_new < d * (1 + tol):
            break
        d = d_new
    return R


def sphere_centroid(lat, lon, w):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    v = np.array([(w * np.cos(la) * np.cos(lo)).sum(), (w * np.cos(la) * np.sin(lo)).sum(), (w * np.sin(la)).sum()])
    v /= np.linalg.norm(v)
    return float(np.rad2deg(np.arcsin(v[2]))), float(np.mod(np.rad2deg(np.arctan2(v[1], v[0])), 360))


def poles(load, lat, lon):
    """Centre of the strongest lobe, and of the opposite lobe if it is at least half as strong."""
    i = np.argmax(np.abs(load))
    s = np.sign(load[i])
    m = (load * s) >= 0.5 * abs(load[i])
    c1 = sphere_centroid(lat[m], lon[m], np.abs(load[m]))
    opp = -load * s
    c2 = (np.nan, np.nan)
    if opp.max() >= 0.5 * abs(load[i]):
        m2 = opp >= 0.5 * opp.max()
        c2 = sphere_centroid(lat[m2], lon[m2], opp[m2])
    return c1, c2


def decorrelation_km(an, lat, lon, rng, nsample=300):
    z = (an - an.mean(0)) / np.where(an.std(0) > 0, an.std(0), 1)
    pick = rng.choice(z.shape[1], min(nsample, z.shape[1]), replace=False)
    r = z[:, pick].T @ z / z.shape[0]
    d = great_circle_km(lat[pick][:, None], lon[pick][:, None], lat[None], lon[None])
    edges = np.arange(0, 12001, 250)
    which = np.digitize(d.ravel(), edges) - 1
    mean_r = np.array([r.ravel()[which == b].mean() if (which == b).any() else np.nan for b in range(edges.size - 1)])
    below = np.where(mean_r < 1 / np.e)[0]
    return float(edges[below[0]] + 125) if below.size else float("nan"), mean_r


def build(seed=0):
    rng = np.random.default_rng(seed)
    dom = domains()
    A, B, meta = {}, {}, {"nodes": [], "decorrelation_km": {}, "variance_kept": {}}
    for var in VARS:
        mask = dom[var]
        an = anomalies(era5_raw(var), MONTHS, YEARS, order=2)        # (NT, 72, 144)
        anm = an[:, mask]
        scale = anm.std(0) if STANDARDISE[var] else np.ones(anm.shape[1])
        lat, lon = LAT2[mask], LON2[mask]
        sw = np.sqrt(np.cos(np.deg2rad(lat)))
        X = anm / scale * sw
        n = NCOMP[var]
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        L = Vt[:n].T * S[:n] / np.sqrt(NT - 1)
        R = varimax(L)
        Lr = L @ R
        Wp = (Vt[:n].T / S[:n] * np.sqrt(NT - 1)) @ R
        evr = (Lr**2).sum(0) / ((S**2).sum() / (NT - 1))
        order = np.argsort(-evr)
        Lr, Wp, evr = Lr[:, order], Wp[:, order], evr[order]
        sgn = np.sign(Lr[np.abs(Lr).argmax(0), np.arange(n)])
        Lr, Wp = Lr * sgn, Wp * sgn
        W = sw[:, None] * Wp
        series = (anm / scale) @ W
        an_all = np.where(np.isfinite(an), an, 0.0).reshape(NT, -1)
        pattern = (an_all.T @ series / NT).T.reshape(n, *mask.shape)   # regression map, physical units
        c1, c2 = zip(*[poles(Lr[:, k] / sw, lat, lon) for k in range(n)])
        A[var] = dict(mask=mask, scale=scale, W=W, norm=np.ones(n), pattern=pattern,
                      c1=np.array(c1), c2=np.array(c2), evr=evr)
        meta["variance_kept"][var] = float(evr.sum())
        L_km, _ = decorrelation_km(anm, lat, lon, rng)
        meta["decorrelation_km"][var] = L_km

        # ---- decomposition B: k-means on the leading 30 PCs of each cell plus position
        from sklearn.cluster import KMeans

        F = Vt[:30].T * S[:30]
        F = F / np.linalg.norm(F, axis=1, keepdims=True)
        la, lo = np.deg2rad(lat), np.deg2rad(lon)
        xyz = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        km = KMeans(n_clusters=n, n_init=10, random_state=seed).fit(np.c_[F, 0.7 * xyz], sample_weight=sw**2)
        WB = np.zeros((mask.sum(), n))
        for k in range(n):
            m = km.labels_ == k
            WB[m, k] = sw[m] ** 2 / (sw[m] ** 2).sum()
        sB = (anm / scale) @ WB
        normB = sB.std(0)
        sB = sB / normB
        order = np.argsort(-((WB > 0).astype("f8").T @ sw**2))
        WB, normB, sB = WB[:, order], normB[order], sB[:, order]
        patB = (an_all.T @ sB / NT).T.reshape(n, *mask.shape)
        cB = np.array([sphere_centroid(lat[WB[:, k] > 0], lon[WB[:, k] > 0], WB[WB[:, k] > 0, k]) for k in range(n)])
        labels = np.full(mask.shape, -1)
        labels[mask] = WB.argmax(1)
        B[var] = dict(mask=mask, scale=scale, W=WB, norm=normB, pattern=patB,
                      c1=cB, c2=np.full((n, 2), np.nan), evr=np.full(n, np.nan), labels=labels)
        for k in range(n):
            meta["nodes"].append({"id": f"{var}{k + 1:02d}", "var": var, "k": k,
                                  "A": {"lat": c1[k][0], "lon": c1[k][1], "lat2": c2[k][0], "lon2": c2[k][1], "evr": float(evr[k])},
                                  "B": {"lat": float(cB[k, 0]), "lon": float(cB[k, 1])}})
        print(f"{var}: {mask.sum()} cells, {n} modes keep {evr.sum():.2f} of variance, L={L_km:.0f} km", flush=True)
    for name, dec in (("A", A), ("B", B)):
        np.savez_compressed(PROC / f"regions_{name}.npz", **{f"{v}__{k}": a for v, d in dec.items() for k, a in d.items()})
    (RESULTS / "nodes.json").write_text(json.dumps(meta, indent=1).replace("NaN", "null"))
    return A, B, meta


def load(name="A"):
    z = np.load(PROC / f"regions_{name}.npz")
    dec = {}
    for key in z.files:
        v, k = key.split("__")
        dec.setdefault(v, {})[k] = z[key]
    return dec


def node_ids(variables=VARS):
    return [f"{v}{k + 1:02d}" for v in variables for k in range(NCOMP[v])]


def project(dec, fields, months, years, variables=VARS, order=2):
    """fields: var -> raw array (nt, 72, 144) in ERA5 units. Returns (nt, n_nodes), not yet
    standardised by calendar month."""
    out = []
    for var in variables:
        d = dec[var]
        an = anomalies(fields[var], months, years, order=order)[:, d["mask"]]
        out.append((an / d["scale"]) @ d["W"] / d["norm"])
    return np.concatenate(out, axis=1)


def era5_series(dec, t0=0, t1=NT, variables=VARS):
    fields = {v: era5_raw(v)[t0:t1] for v in variables}
    return project(dec, fields, MONTHS[t0:t1], YEARS[t0:t1], variables)


if __name__ == "__main__":
    A, B, meta = build()
    for name, dec in (("A", A), ("B", B)):
        s = era5_series(dec)
        np.save(PROC / f"series_{name}.npy", s)
        print(name, s.shape, "sd range", s.std(0).min().round(3), s.std(0).max().round(3))
