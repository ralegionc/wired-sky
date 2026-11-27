"""Layer 3: audit physical AMIP models and AI emulators against the ERA5 wiring, 1979-2014.

Every run is projected onto the ERA5 region definitions and pushed through the same PCMCI+
call as ERA5. SST nodes are the observed ones in every run (prescribed-ocean design).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import settings as S  # noqa: E402
from causal import (SCORED, amip_assumptions, f1_distance, fit_coefficients, link_sets,  # noqa: E402
                    parent_sets, pcmciplus)
from common import AREA, MODELS, MONTHS, PROC, RESULTS, YEARS, standardize_by_month, tindex  # noqa: E402
from fetch_models import AIMIP, load  # noqa: E402
from regions import NCOMP, era5_raw, node_ids, project  # noqa: E402
from regions import load as load_regions  # noqa: E402

AVARS = ("sst", "zg", "t2m")                  # audit nodes; precipitation is not published by every model
N_SST = NCOMP["sst"]
T0, T1 = tindex(S.AUDIT_YEARS[0], 1), tindex(S.AUDIT_YEARS[1], 12) + 1
NM = T1 - T0
OUT = RESULTS / "audit"
OUT.mkdir(exist_ok=True)


def inventory():
    inv = {}
    for d in sorted(MODELS.iterdir()):
        mem = sorted({p.name.split("_")[0] for p in d.glob("*_zg.npz")} & {p.name.split("_")[0] for p in d.glob("*_tas.npz")})
        if len(mem) >= 3:
            inv[d.name] = mem
    return inv


def run_series(dec, model, member):
    mo, yr = MONTHS[T0:T1], YEARS[T0:T1]
    fields = {"sst": era5_raw("sst")[T0:T1]}
    if model == "ERA5":
        fields["zg"] = era5_raw("zg")[T0:T1]
        fields["t2m"] = era5_raw("t2m")[T0:T1]
    else:
        fields["zg"] = load(model, member, "zg")[0][:NM]
        fields["t2m"] = load(model, member, "tas")[0][:NM]
    return standardize_by_month(project(dec, fields, mo, yr, AVARS), mo)


def one(args):
    name, model, member = args
    f = OUT / f"{name}__{model}__{member}.npz"
    if f.exists():
        return str(f)
    dec = load_regions(name)
    x = run_series(dec, model, member)
    la = amip_assumptions(N_SST, x.shape[1], S.TAU_AUDIT)
    res = pcmciplus(x, S.TAU_AUDIT, S.PC_ALPHA, link_assumptions=la, fdr_method=S.FDR_METHOD)
    np.savez_compressed(f, graph=res["graph"].astype("U3"), val=res["val"], p=res["p"], series=x.astype("f4"))
    return str(f)


def get(name, model, member):
    z = np.load(OUT / f"{name}__{model}__{member}.npz")
    return z["graph"], z["val"], z["series"].astype("f8")


def mean_state_error(inv):
    """Area-weighted RMSE of the 1979-2014 climatology against ERA5, per variable, each
    divided by the across-model median so the three variables can be averaged."""
    ref = {"zg": era5_raw("zg")[T0:T1].mean(0), "tas": era5_raw("t2m")[T0:T1].mean(0), "pr": era5_raw("pr")[T0:T1].mean(0)}
    raw = {}
    for model, mem in inv.items():
        e = {}
        for var in ("zg", "tas", "pr"):
            if not (MODELS / model / f"{mem[0]}_{var}.npz").exists():
                continue
            clim = np.mean([load(model, m, var)[0][:NM].mean(0) for m in mem], axis=0)
            e[var] = float(np.sqrt((((clim - ref[var]) ** 2) * AREA).sum() / AREA.sum()))
        raw[model] = e
    med = {v: np.median([e[v] for e in raw.values() if v in e]) for v in ("zg", "tas", "pr")}
    return {m: {"rmse": e, "score": float(np.mean([e[v] / med[v] for v in ("zg", "tas") if v in e]))} for m, e in raw.items()}


def coef_is_ocean(par, targets, pairs):
    """Boolean mask over the coefficient vector: True where the parent is an SST node."""
    m = [i < N_SST for j in sorted(par) if par.get(j) and j in targets for i, _ in par[j]]
    return np.array(m + [False] * len(pairs), bool)


def score(name, inv, nodes):
    ids = node_ids(AVARS)
    gE, vE, xE = get(name, "ERA5", "obs")
    LE = link_sets(gE, vE, N_SST)
    LE_pair = link_sets(gE, vE, N_SST, lag_exact=False)
    par = parent_sets(gE, N_SST)
    atm = list(range(N_SST, len(ids)))
    pairs = sorted((i, j) for i, j, _ in LE["contemp_atm"])
    thE, _ = fit_coefficients(xE, par, S.TAU_AUDIT, targets=atm, contemp_pairs=pairs)
    ocE = coef_is_ocean(par, atm, pairs)
    extra = {(i, j, s) for i, j, s in LE["contemp_sst_atm"] if abs(nodes[i]["lat"]) > 20}
    trop = LE["contemp_sst_atm"] - extra
    rows, runs = [], {}
    for model, mem in inv.items():
        L, Lp, th, X, G = {}, {}, {}, {}, {}
        for m in mem:
            g, v, x = get(name, model, m)
            L[m], Lp[m] = link_sets(g, v, N_SST), link_sets(g, v, N_SST, lag_exact=False)
            th[m], _ = fit_coefficients(x, par, S.TAU_AUDIT, targets=atm, contemp_pairs=pairs)
            X[m], G[m] = x, g
            runs[(model, m)] = (L[m], th[m])
        # Like-for-like floor for the continuous distance. The ERA5 coefficients are fitted on
        # links that were selected for being significant in ERA5, which inflates them. So the
        # floor treats each member in turn as the "observation": select its links, fit them in
        # that member and in every other member, and take the difference.
        sel, sel_atm, sel_oc = [], [], []
        for a in mem:
            par_a = parent_sets(G[a], N_SST)
            pairs_a = sorted((i, j) for i, j, _ in L[a]["contemp_atm"])
            ta, _ = fit_coefficients(X[a], par_a, S.TAU_AUDIT, targets=atm, contemp_pairs=pairs_a)
            for b in mem:
                if b != a:
                    tb, _ = fit_coefficients(X[b], par_a, S.TAU_AUDIT, targets=atm, contemp_pairs=pairs_a)
                    sel.append(float(np.sqrt(np.mean((ta - tb) ** 2))))
                    oc = coef_is_ocean(par_a, atm, pairs_a)
                    sel_atm.append(float(np.sqrt(np.mean((ta - tb)[~oc] ** 2))))
                    if oc.any():
                        sel_oc.append(float(np.sqrt(np.mean((ta - tb)[oc] ** 2))))
        pr = list(combinations(mem, 2))
        cross = [f1_distance(L[m], LE) for m in mem]
        selfd = [f1_distance(L[a], L[b]) for a, b in pr]
        cross_p = [f1_distance(Lp[m], LE_pair) for m in mem]
        self_p = [f1_distance(Lp[a], Lp[b]) for a, b in pr]
        rms = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
        cross_c = [rms(th[m], thE) for m in mem]
        self_c = sel
        self_unselected = [rms(th[a], th[b]) for a, b in pr]
        ens = np.mean([X[m] for m in mem], axis=0)
        forced_r = [float(np.corrcoef(ens[:, k], xE[:, k])[0, 1]) for k in atm]
        member_r = [float(np.mean([np.corrcoef(X[m][:, k], xE[:, k])[0, 1] for m in mem])) for k in atm]
        share = lambda ref: float(np.mean([len(L[m]["contemp_sst_atm"] & ref) / max(len(ref), 1) for m in mem]))  # noqa: E731
        rows.append({
            "model": model, "kind": "AI" if model in AIMIP else "physical", "members": len(mem),
            "n_links": float(np.mean([sum(len(L[m][c]) for c in SCORED) for m in mem])),
            "f1_cross": float(np.mean(cross)), "f1_self": float(np.mean(selfd)), "f1_self_max": float(np.max(selfd)),
            "f1_excess": float(np.mean(cross) - np.mean(selfd)),
            "f1pair_cross": float(np.mean(cross_p)), "f1pair_self": float(np.mean(self_p)),
            "f1pair_excess": float(np.mean(cross_p) - np.mean(self_p)),
            "coef_cross": float(np.mean(cross_c)), "coef_self": float(np.mean(self_c)),
            "coef_excess": float(np.mean(cross_c) - np.mean(self_c)),
            "coef_self_unselected": float(np.mean(self_unselected)),
            # the same distance split into atmosphere-internal coefficients and ocean-parent ones
            "coef_atm_cross": float(np.mean([rms(th[m][~ocE], thE[~ocE]) for m in mem])), "coef_atm_self": float(np.mean(sel_atm)),
            "coef_atm_excess": float(np.mean([rms(th[m][~ocE], thE[~ocE]) for m in mem]) - np.mean(sel_atm)),
            "coef_ocean_cross": float(np.mean([rms(th[m][ocE], thE[ocE]) for m in mem])) if ocE.any() else None,
            "coef_ocean_self": float(np.mean(sel_oc)) if sel_oc else None,
            "ocean_coef_ratio": float(np.mean([np.abs(th[m][ocE]).mean() for m in mem]) / np.abs(thE[ocE]).mean()) if ocE.any() else None,
            "n_contemp_sst_atm": float(np.mean([len(L[m]["contemp_sst_atm"]) for m in mem])),
            "n_lagged_sst_atm": float(np.mean([len(L[m]["lagged_sst_atm"]) for m in mem])),
            "indistinguishable_f1": bool(np.mean(cross) <= np.max(selfd)),
            "indistinguishable_coef": bool(np.mean(cross_c) <= np.max(self_c)),
            "share_contemp_extratropical": share(extra), "share_contemp_tropical": share(trop),
            "forced_r_mean": float(np.mean(forced_r)), "member_r_mean": float(np.mean(member_r)),
            "forced_r": dict(zip([ids[k] for k in atm], forced_r)),
        })
    ref = {"n_links": sum(len(LE[c]) for c in SCORED), "by_category": {c: len(LE[c]) for c in LE},
           "n_contemp_extratropical": len(extra), "n_contemp_tropical": len(trop), "n_coefficients": int(thE.size),
           "n_ocean_coefficients": int(ocE.sum()), "n_lagged_atm_atm_cross": sum(i != j for i, j, _, _ in LE["lagged_atm_atm"])}
    return rows, ref, runs, (LE, thE)


def main():
    inv = inventory()
    print({k: len(v) for k, v in inv.items()}, flush=True)
    jobs = [(name, "ERA5", "obs") for name in ("A", "B")]
    jobs += [(name, model, m) for name in ("A", "B") for model, mem in inv.items() for m in mem]
    with ProcessPoolExecutor(max_workers=12) as ex:
        for k, _ in enumerate(ex.map(one, jobs), 1):
            if k % 20 == 0:
                print(f"  {k}/{len(jobs)} graphs", flush=True)
    ms = mean_state_error(inv)
    meta = json.loads((RESULTS / "nodes.json").read_text())["nodes"]
    out = {}
    for name in ("A", "B"):
        nodes = [nd[name] for nd in meta if nd["var"] in AVARS]
        rows, ref, runs, (LE, thE) = score(name, inv, nodes)
        for r in rows:
            r["mean_state"] = ms[r["model"]]["score"]
            r["mean_state_rmse"] = ms[r["model"]]["rmse"]
        out[name] = {"era5": ref, "models": rows}
        # distance matrix between all runs and ERA5 (for the map of models)
        keys = [("ERA5", "obs")] + list(runs)
        sets = [LE] + [runs[k][0] for k in runs]
        D = np.array([[f1_distance(a, b) for b in sets] for a in sets])
        np.savez_compressed(RESULTS / f"audit_dist_{name}.npz", D=D, keys=np.array([f"{a}|{b}" for a, b in keys]))
    (RESULTS / "audit.json").write_text(json.dumps(out, indent=1))
    for name in ("A", "B"):
        print(f"decomposition {name}: ERA5 scored links {out[name]['era5']['n_links']}")
        for r in sorted(out[name]["models"], key=lambda r: r["f1_excess"]):
            print(f"  {r['kind']:8s} {r['model']:18s} links {r['n_links']:5.1f}  D_era5 {r['f1_cross']:.3f}  D_self {r['f1_self']:.3f}  "
                  f"excess {r['f1_excess']:+.3f}  coef {r['coef_cross']:.3f} vs floor {r['coef_self']:.3f} | atm-only {r['coef_atm_cross']:.3f} vs {r['coef_atm_self']:.3f} | ocean links {r['n_contemp_sst_atm']:.1f} share {r['share_contemp_extratropical']:.2f} coef ratio {r['ocean_coef_ratio']:.2f} |  forced r {r['forced_r_mean']:.2f}  mean-state {r['mean_state']:.2f}")


if __name__ == "__main__":
    main()
