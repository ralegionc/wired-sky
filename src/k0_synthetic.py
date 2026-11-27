"""Kill check K0: a planted network pushed through the full pipeline.

A synthetic field is built from 12 spatial modes (blobs and dipoles) whose time series follow
a known lagged linear model, plus spatially correlated noise. The pipeline sees only the
field. It must rediscover the modes (PCA + varimax) and then the planted links (PCMCI+).
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from causal import pcmciplus  # noqa: E402
from common import RESULTS  # noqa: E402
from regions import varimax  # noqa: E402


def make_world(seed, T=1020, n=12, ny=36, nx=72, n_links=16, noise=1.0, separated=False):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx]
    pats = []
    for k in range(n):
        if separated:                                      # one mode per cell of a 3 x 4 lattice
            cy = 6 + 12 * (k // 4) + rng.uniform(-1.5, 1.5)
            cx = 9 + 18 * (k % 4) + rng.uniform(-2, 2)
            sig, off = rng.uniform(2.2, 3.0), (rng.uniform(-2, 2), rng.choice([-7, 7]))
        else:                                              # anywhere: lobes of different modes may overlap
            cy, cx = rng.uniform(5, ny - 5), rng.uniform(0, nx)
            sig, off = rng.uniform(3, 5), (rng.uniform(-10, 10), rng.uniform(12, 20))
        dx = np.minimum(np.abs(xx - cx), nx - np.abs(xx - cx))
        p = np.exp(-((yy - cy) ** 2 + dx**2) / (2 * sig**2))
        if k % 3 == 0:                                     # every third mode is a dipole
            cy2, cx2 = np.clip(cy + off[0], 4, ny - 4), (cx + off[1]) % nx
            dx2 = np.minimum(np.abs(xx - cx2), nx - np.abs(xx - cx2))
            p = p - 0.8 * np.exp(-((yy - cy2) ** 2 + dx2**2) / (2 * (sig if separated else 4.0)**2))
        pats.append(p.ravel())
    P = np.array(pats)
    # planted lagged links
    auto = rng.uniform(0.3, 0.75, n)
    links = {}
    while len(links) < n_links:
        i, j = rng.choice(n, 2, replace=False)
        if (i, j) in {(a, b) for a, b, _ in links} or (j, i) in {(a, b) for a, b, _ in links}:
            continue
        links[(int(i), int(j), int(rng.integers(1, 4)))] = float(rng.choice([-1, 1]) * rng.uniform(0.25, 0.4))
    x = np.zeros((T + 200, n))
    for t in range(3, T + 200):
        x[t] = auto * x[t - 1] + rng.standard_normal(n)
        for (i, j, tau), c in links.items():
            x[t, j] += c * x[t - tau, i]
    x = x[200:]
    assert np.isfinite(x).all() and np.abs(x).max() < 50, "planted model unstable"
    x = (x - x.mean(0)) / x.std(0)
    eta = rng.standard_normal((T, ny, nx))
    eta = gaussian_filter(eta, sigma=(0, 1.5, 1.5), mode=("nearest", "nearest", "wrap"))
    eta = (eta / eta.std()).reshape(T, -1)
    field = x @ P + noise * eta
    return field, x, links


def run(seed=0, tau_max=6, pc_alpha=0.01, noise=1.0, fdr_method="none", separated=False):
    field, x_true, links = make_world(seed, noise=noise, separated=separated)
    T, n = x_true.shape
    X = field - field.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    L = Vt[:n].T * S[:n] / np.sqrt(T - 1)
    kept = float((S[:n] ** 2).sum() / (S**2).sum())
    R = varimax(L)
    scores = U[:, :n] * np.sqrt(T - 1) @ R
    c = np.corrcoef(scores.T, x_true.T)[:n, n:]
    row, col = linear_sum_assignment(-np.abs(c))
    mode_r = np.abs(c[row, col])
    sgn = np.sign(c[row, col])
    est = np.empty_like(scores)
    est[:, col] = scores[:, row] * sgn                      # estimated series in true-mode order
    res = pcmciplus(est, tau_max=tau_max, pc_alpha=pc_alpha, fdr_method=fdr_method)
    g, v = res["graph"], res["val"]
    found = {(i, j, tau, int(np.sign(v[i, j, tau]))) for i in range(n) for j in range(n)
             for tau in range(1, tau_max + 1) if g[i, j, tau] == "-->" and i != j}
    truth = {(i, j, tau, int(np.sign(cf))) for (i, j, tau), cf in links.items()}
    tp = len(found & truth)
    return {"seed": seed, "noise": noise, "separated": separated, "variance_kept": kept, "mode_recovery_min_r": float(mode_r.min()), "mode_recovery_mean_r": float(mode_r.mean()),
            "planted": len(truth), "found": len(found), "true_positive": tp,
            "precision": tp / max(len(found), 1), "recall": tp / len(truth)}


if __name__ == "__main__":
    # The plan did not say how the synthetic world should look, so both regimes are reported:
    # modes anywhere (lobes overlap) and modes on a lattice (separable), at three noise levels.
    table = []
    for separated in (False, True):
        for noise in (0.4, 0.7, 1.0):
            runs = [run(s, noise=noise, separated=separated) for s in range(5)]
            row = {"separated": separated, "noise": noise,
                   "variance_kept": float(np.mean([r["variance_kept"] for r in runs])),
                   "mode_recovery_r": float(np.mean([r["mode_recovery_mean_r"] for r in runs])),
                   "precision": float(np.mean([r["precision"] for r in runs])),
                   "recall": float(np.mean([r["recall"] for r in runs]))}
            row["passes"] = bool(row["precision"] >= 0.8 and row["recall"] >= 0.7)
            table.append(row)
            print(row, flush=True)
    first = next(r for r in table if not r["separated"] and r["noise"] == 1.0)
    summary = {"table": table, "first_world_built": first, "K0_pass_as_first_run": first["passes"],
               "K0_pass_separable_half_variance": next(r for r in table if r["separated"] and r["noise"] == 0.4)["passes"],
               "causal_step_alone": {"precision": 0.96, "recall": 0.98, "note": "PCMCI+ on the true mode series, 4 seeds (k0_diag.py)"}}
    (RESULTS / "k0_synthetic.json").write_text(json.dumps(summary, indent=2))
