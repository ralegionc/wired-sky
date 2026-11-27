"""Layer 5: Quebec outcomes conditioned on teleconnection state, with conformal intervals.

For each outcome a trend-only model (the climatology baseline) is compared with trend plus
the prior-season state of the nodes matched to Nino 3.4, PDO, NAO/AO and AMO. Intervals are
jackknife+ at 90 percent, evaluated on years the model never saw (nested leave-one-out).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import MONTHS, PROC, RAW, RESULTS, Y0, YEARS, standardize_by_month  # noqa: E402
from regions import node_ids  # noqa: E402

Q = RAW / "quebec"
ALPHA = 0.10
LAMBDAS = (0.1, 1.0, 10.0, 100.0)


# ------------------------------------------------------------------ outcomes
def outcome_area():
    s = pd.read_csv(Q / "area_burned_qc.csv", index_col=0)["area_ha"]
    s = s[(s.index <= 2024) & (s > 0)]
    return np.log10(s), "log10 area burned (ha), Quebec", (12, 1, 2)       # predictors: Dec-Feb before the fire season


def outcome_inflow(min_rivers=4):
    d = pd.read_csv(Q / "discharge_monthly.csv")
    d["year"] = d.date.str[:4].astype(int)
    d["month"] = d.date.str[5:7].astype(int)
    d = d[d.month.between(4, 9)]
    g = d.groupby(["station", "year"]).q.agg(["mean", "count"]).reset_index()
    g = g[g["count"] == 6]
    wide = g.pivot(index="year", columns="station", values="mean")
    wide = wide.loc[:, wide.notna().sum() >= 30]
    z = (wide - wide.mean()) / wide.std()
    comp = z.mean(1)[z.notna().sum(1) >= min_rivers]
    comp = comp[comp.index <= 2024]
    return comp, f"April-September river discharge, composite of {wide.shape[1]} unregulated rivers (z)", (12, 1, 2)


def outcome_hdd():
    d = pd.read_csv(Q / "montreal_monthly.csv", dtype={"station": str})
    d["year"] = d.date.str[:4].astype(int)
    d["month"] = d.date.str[5:7].astype(int)
    d = d[d.month.isin([12, 1, 2]) & d.hdd.notna() & (d.ndays >= 20)].copy()
    full = d.month.map({12: 31, 1: 31, 2: 28.25})
    d["hdd"] = d.hdd * full / d.ndays                 # months with missing days are scaled up, not left short
    d["winter"] = d.year + (d.month == 12)                                   # labelled by the January year
    g = d.groupby(["station", "winter"]).hdd.agg(["sum", "count"]).reset_index()
    wide = g[g["count"] == 3].pivot(index="winter", columns="station", values="sum")
    base = "7025280"
    adj = wide.copy()
    for c in ("7027320", "702S006"):                                         # chain through overlaps
        ref = adj[base] if c == "7027320" else adj[[base, "7027320"]].mean(1)
        both = ref.notna() & wide[c].notna()
        adj[c] = wide[c] + (ref[both].mean() - wide[c][both].mean())
    comp = adj.mean(1)
    comp = comp[(comp.index >= Y0 + 1) & (comp.index <= 2024)]
    return comp, "December-February heating degree days, Montreal", (9, 10, 11)   # predictors: Sep-Nov before


# ------------------------------------------------------------------ predictors
def predictors(season, years):
    modes = json.loads((RESULTS / "k2_modes.json").read_text())["A"]
    ids = node_ids()
    want = []
    for key in ("nino34", "pdo", "nao", "ao", "amo"):
        node = next(r["node"] for r in modes if r["index"] == key)
        if node not in want:
            want.append(node)
    x = standardize_by_month(np.load(PROC / "series_A.npy"), MONTHS)[:, [ids.index(n) for n in want]]
    rows = []
    for y in years:
        sel = np.zeros(len(YEARS), bool)
        for m in season:
            yy = y - 1 if (m >= 9 or (m == 12)) else y        # autumn and December belong to the year before
            sel |= (YEARS == yy) & (MONTHS == m)
        rows.append(x[sel].mean(0) if sel.sum() == len(season) else np.full(len(want), np.nan))
    return np.array(rows), want


# ------------------------------------------------------------------ models and conformal
def ridge_fit(X, y, pen):
    """Closed-form ridge with the penalty picked by leave-one-out on the training rows.
    Columns flagged pen=0 (intercept, trend) are never shrunk."""
    best = None
    for lam in LAMBDAS:
        A = X.T @ X + lam * np.diag(pen)
        Ainv = np.linalg.inv(A)
        beta = Ainv @ X.T @ y
        h = np.einsum("ij,jk,ik->i", X, Ainv, X)
        loo = ((y - X @ beta) / (1 - h)) ** 2
        if best is None or loo.mean() < best[0]:
            best = (loo.mean(), beta)
    return best[1]


def jackknife_plus(X, y, xt, pen, alpha=ALPHA):
    n = len(y)
    lo, hi = np.empty(n), np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        b = ridge_fit(X[keep], y[keep], pen)
        r = abs(y[i] - X[i] @ b)
        mu = xt @ b
        lo[i], hi[i] = mu - r, mu + r
    k_lo = int(np.floor(alpha * (n + 1)))
    k_hi = int(np.ceil((1 - alpha) * (n + 1)))
    lo_s, hi_s = np.sort(lo), np.sort(hi)
    return (lo_s[max(k_lo - 1, 0)] if k_lo >= 1 else -np.inf), (hi_s[min(k_hi - 1, n - 1)] if k_hi <= n else np.inf)


def evaluate(X, y, pen):
    n = len(y)
    lo, hi, mu = np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        keep = np.arange(n) != t
        lo[t], hi[t] = jackknife_plus(X[keep], y[keep], X[t], pen)
        mu[t] = X[t] @ ridge_fit(X[keep], y[keep], pen)
    cover = float(((y >= lo) & (y <= hi)).mean())
    return {"coverage": cover, "width": float(np.mean(hi - lo)), "rmse": float(np.sqrt(np.mean((y - mu) ** 2)))}, lo, hi, mu


def run_outcome(key, fn, n_perm=200, seed=0):
    rng = np.random.default_rng(seed)
    s, label, season = fn()
    years = s.index.values.astype(int)
    P, names = predictors(season, years)
    ok = np.isfinite(P).all(1) & np.isfinite(s.values)
    years, y, P = years[ok], s.values[ok].astype("f8"), P[ok]
    t = (years - years.mean()) / years.std()
    base = np.c_[np.ones(len(y)), t]
    Pz = (P - P.mean(0)) / P.std(0)
    full = np.c_[base, Pz]
    pen_b, pen_f = np.zeros(2), np.r_[0, 0, np.ones(Pz.shape[1])]
    rb, lo_b, hi_b, mu_b = evaluate(base, y, pen_b)
    rf, lo_f, hi_f, mu_f = evaluate(full, y, pen_f)
    ratio = rf["width"] / rb["width"]
    perm = []
    for _ in range(n_perm):
        sh = rng.permutation(len(y))
        perm.append(evaluate(np.c_[base, Pz[sh]], y, pen_f)[0]["width"] / rb["width"])
    perm = np.array(perm)
    res = {"outcome": key, "label": label, "n_years": int(len(y)), "years": [int(years[0]), int(years[-1])],
           "predictor_nodes": names, "predictor_season_months": list(season),
           "baseline": rb, "teleconnection": rf, "width_ratio": float(ratio),
           "width_change_pct": float(100 * (ratio - 1)), "rmse_change_pct": float(100 * (rf["rmse"] / rb["rmse"] - 1)),
           "perm_p_width": float((1 + (perm <= ratio).sum()) / (n_perm + 1)),
           "perm_width_ratio_p05_p50": [float(np.percentile(perm, 5)), float(np.percentile(perm, 50))],
           "passes_H5": bool(ratio <= 0.90 and abs(rf["coverage"] - 0.90) <= 0.07),
           "series": {"year": years.tolist(), "y": y.tolist(), "lo_base": lo_b.tolist(), "hi_base": hi_b.tolist(),
                      "lo_tele": lo_f.tolist(), "hi_tele": hi_f.tolist(), "mu_tele": mu_f.tolist(), "mu_base": mu_b.tolist()}}
    return res


if __name__ == "__main__":
    out = [run_outcome(k, f) for k, f in (("area_burned", outcome_area), ("inflow_proxy", outcome_inflow), ("heating", outcome_hdd))]
    summ = {"H5_supported": bool(any(r["passes_H5"] for r in out)), "outcomes": out}
    (RESULTS / "quebec.json").write_text(json.dumps(summ, indent=1))
    for r in out:
        print(f"{r['outcome']:13s} n={r['n_years']} {r['years']}  baseline cov {r['baseline']['coverage']:.2f} width {r['baseline']['width']:.3g} | "
              f"tele cov {r['teleconnection']['coverage']:.2f} width {r['teleconnection']['width']:.3g}  "
              f"change {r['width_change_pct']:+.1f}% (perm p={r['perm_p_width']:.3f})  rmse {r['rmse_change_pct']:+.1f}%  H5={r['passes_H5']}")
    print("H5 supported:", summ["H5_supported"])
