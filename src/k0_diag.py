"""Where does the planted-network check lose precision: the causal step or the region step?"""
import sys, json
import numpy as np
sys.path.insert(0, "src")
from k0_synthetic import make_world
from causal import pcmciplus

def score(x, links, tau_max=6, alpha=0.01, minval=0.0):
    n = x.shape[1]
    res = pcmciplus(x, tau_max=tau_max, pc_alpha=alpha, fdr_method="none")
    g, v = res["graph"], res["val"]
    found = {(i, j, t, int(np.sign(v[i, j, t]))) for i in range(n) for j in range(n) for t in range(1, tau_max + 1)
             if g[i, j, t] == "-->" and i != j and abs(v[i, j, t]) >= minval}
    truth = {(i, j, t, int(np.sign(c))) for (i, j, t), c in links.items()}
    pairs_f = {(i, j) for i, j, _, _ in found}; pairs_t = {(i, j) for i, j, _, _ in truth}
    tp = len(found & truth)
    return tp / max(len(found), 1), tp / len(truth), len(pairs_f & pairs_t) / max(len(pairs_f), 1), len(found)

rows = []
for seed in range(4):
    field, x, links = make_world(seed, noise=0.4)
    for mv in (0.0, 0.1, 0.15):
        p, r, pp, nf = score(x, links, minval=mv)
        rows.append(("true series", mv, p, r, pp, nf))
for key in sorted({(a, b) for a, b, *_ in rows}):
    sel = [r for r in rows if (r[0], r[1]) == key]
    print(f"{key[0]:12s} |val|>={key[1]:.2f}  precision {np.mean([s[2] for s in sel]):.2f} recall {np.mean([s[3] for s in sel]):.2f} pair-precision {np.mean([s[4] for s in sel]):.2f} found {np.mean([s[5] for s in sel]):.0f}", flush=True)
