"""Compare ways of turning rotated patterns into node series on the planted world."""
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "src")
from k0_synthetic import make_world
from causal import pcmciplus
from regions import varimax

def links_score(est, links, tau_max=6):
    n = est.shape[1]
    res = pcmciplus(est, tau_max=tau_max, pc_alpha=0.01, fdr_method="none")
    g, v = res["graph"], res["val"]
    found = {(i, j, t, int(np.sign(v[i, j, t]))) for i in range(n) for j in range(n) for t in range(1, tau_max + 1) if g[i, j, t] == "-->" and i != j}
    truth = {(i, j, t, int(np.sign(c))) for (i, j, t), c in links.items()}
    tp = len(found & truth)
    return tp / max(len(found), 1), tp / len(truth), len(found)

def align(scores, x_true):
    n = x_true.shape[1]
    c = np.corrcoef(scores.T, x_true.T)[:n, n:]
    row, col = linear_sum_assignment(-np.abs(c))
    est = np.empty_like(scores)
    est[:, col] = scores[:, row] * np.sign(c[row, col])
    return est, np.abs(c[row, col])

def core_weights(Lr, frac):
    W = np.zeros_like(Lr)
    for k in range(Lr.shape[1]):
        l = Lr[:, k]; i = np.argmax(np.abs(l)); s = np.sign(l[i])
        m = (l * s) >= frac * abs(l[i])
        W[m, k] = s / m.sum()
        opp = -l * s
        if opp.max() >= 0.5 * abs(l[i]):
            m2 = opp >= frac * opp.max()
            W[m2, k] = -s / m2.sum()
    return W

out = {}
for noise in (0.4, 0.6):
    for seed in range(4):
        field, x, links = make_world(seed, noise=noise)
        T, n = x.shape
        X = field - field.mean(0)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        L = Vt[:n].T * S[:n] / np.sqrt(T - 1)
        R = varimax(L); Lr = L @ R
        cands = {"varimax scores": (U[:, :n] * np.sqrt(T - 1)) @ R}
        for frac in (0.5, 0.7):
            cands[f"core mean >={frac}"] = X @ core_weights(Lr, frac)
        cands["loading weighted"] = X @ (Lr / np.abs(Lr).sum(0))
        for name, sc in cands.items():
            sc = (sc - sc.mean(0)) / sc.std(0)
            est, r = align(sc, x)
            p, rc, nf = links_score(est, links)
            out.setdefault((noise, name), []).append((r.mean(), r.min(), p, rc, nf))
for (noise, name), v in out.items():
    v = np.array(v)
    print(f"noise {noise} {name:18s} mode r {v[:,0].mean():.2f} (min {v[:,1].min():.2f})  precision {v[:,2].mean():.2f} recall {v[:,3].mean():.2f} found {v[:,4].mean():.0f}", flush=True)
