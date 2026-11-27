"""Layer 1: the causal atlas on ERA5, 1940-2024, with bootstrap link frequencies, the
teleconnection filter (H1) and the textbook-link kill check (K3)."""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import settings as S  # noqa: E402
from causal import pcmciplus  # noqa: E402
from common import AREA, LAT, LON, MONTHS, PROC, RESULTS, YEARS, anomalies, great_circle_km, standardize_by_month  # noqa: E402
from regions import NCOMP, VARS, era5_raw, node_ids  # noqa: E402

LAT2, LON2 = np.meshgrid(LAT, LON, indexing="ij")


def node_table(name):
    meta = json.loads((RESULTS / "nodes.json").read_text())
    rows = []
    for nd in meta["nodes"]:
        p = nd[name]
        poles = [(p["lat"], p["lon"])]
        if p.get("lat2") is not None:
            poles.append((p["lat2"], p["lon2"]))
        rows.append({"id": nd["id"], "var": nd["var"], "poles": poles})
    return rows, meta["decorrelation_km"]


def pole_distance(a, b):
    return min(float(great_circle_km(p[0], p[1], q[0], q[1])) for p in a["poles"] for q in b["poles"])


def extract_links(res, nodes, L):
    g, v = res["graph"], res["val"]
    n, _, T = g.shape
    freq = res.get("boot_freq")
    bg = res.get("boot_graph")
    links = []
    for i in range(n):
        for j in range(n):
            for tau in range(T):
                if g[i, j, tau] == "" or (tau == 0 and i >= j) or (tau > 0 and g[i, j, tau] != "-->") or i == j:
                    continue
                d = pole_distance(nodes[i], nodes[j])
                lim = 2 * max(L[nodes[i]["var"]], L[nodes[j]["var"]])
                bf = None
                if freq is not None:
                    bf = float(freq[i, j, tau]) if bg[i, j, tau] != "" else 0.0
                links.append({"src": nodes[i]["id"], "dst": nodes[j]["id"], "i": i, "j": j, "lag": tau,
                              "kind": g[i, j, tau], "val": float(v[i, j, tau]), "boot": bf,
                              "km": d, "tele": bool(d > lim), "cross": nodes[i]["var"] != nodes[j]["var"]})
    return links


def box_series(var, lat0, lat1, lon0, lon1):
    an = anomalies(era5_raw(var), MONTHS, YEARS, order=2)
    lon = np.where(LON2 > 180, LON2 - 360, LON2) if lon0 < 0 else LON2
    m = (LAT2 >= lat0) & (LAT2 <= lat1) & (lon >= lon0) & (lon <= lon1) & np.isfinite(an).all(0)
    return (an[:, m] * AREA[m]).sum(1) / AREA[m].sum()


def best_node(series, target, ids, var):
    cand = [k for k, i in enumerate(ids) if i.startswith(var)]
    r = [np.corrcoef(series[:, k], target)[0, 1] for k in cand]
    k = int(np.argmax(np.abs(r)))
    return cand[k], float(r[k])


def has_link(links, i, j, lags, sign, min_boot=0.5, either_way_at_zero=True):
    """Direct link i -> j at one of the lags with the expected sign (after accounting for the
    arbitrary sign of the two node series). Returns the best matching link or None."""
    best = None
    for l in links:
        fwd = l["i"] == i and l["j"] == j
        rev0 = either_way_at_zero and l["lag"] == 0 and l["i"] == j and l["j"] == i
        if (fwd or rev0) and l["lag"] in lags and np.sign(l["val"]) == sign and (l["boot"] is None or l["boot"] >= min_boot):
            if best is None or abs(l["val"]) > abs(best["val"]):
                best = l
    return best


def k3(series, links, ids, modes):
    """Textbook links. Node identities come from the mode match (K2) or from box indices."""
    pick = {r["index"]: (ids.index(r["node"]), np.sign(r["r"])) for r in modes}
    enso, s_enso = pick["nino34"]
    pna, s_pna = pick["pna"]
    nao, s_nao = pick["nao"]
    iob, r_iob = best_node(series, box_series("sst", -20, 20, 40, 110), ids, "sst")
    tna, r_tna = best_node(series, box_series("sst", 5, 25, -60, -15), ids, "sst")
    eur, r_eur = best_node(series, box_series("t2m", 45, 65, 0, 40), ids, "t2m")
    checks = [
        ("El Nino raises the Pacific/North America height pattern", enso, pna, range(0, 3), s_enso * s_pna),
        ("El Nino warms the Indian Ocean 2 to 6 months later", enso, iob, range(2, 7), s_enso * np.sign(r_iob)),
        ("El Nino warms the tropical North Atlantic 2 to 6 months later", enso, tna, range(2, 7), s_enso * np.sign(r_tna)),
        ("A positive North Atlantic Oscillation warms northern Europe", nao, eur, range(0, 2), s_nao * np.sign(r_eur)),
    ]
    out = []
    for label, i, j, lags, sign in checks:
        l = has_link(links, i, j, set(lags), sign)
        any_sig = has_link(links, i, j, set(lags), sign, min_boot=0.0)
        out.append({"check": label, "src": ids[i], "dst": ids[j], "lags": [min(lags), max(lags)],
                    "found": l is not None, "lag": l["lag"] if l else None, "val": l["val"] if l else None,
                    "boot": l["boot"] if l else (any_sig["boot"] if any_sig else None),
                    "in_graph_but_unstable": bool(l is None and any_sig is not None)})
    return out


def _boot_pass(args):
    """One bootstrap pass: resample one-year blocks of time (lags kept intact) and rerun PCMCI+."""
    name, seed = args
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    out = RESULTS / f"boot_{name}"
    f = out / f"{seed:03d}.npz"
    if f.exists():
        return seed
    series = standardize_by_month(np.load(PROC / f"series_{name}.npy"), MONTHS)
    pc = PCMCI(dataframe=pp.DataFrame(series), cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    pc.dataframe.bootstrap = {"boot_blocklength": S.BOOT_BLOCK, "random_state": np.random.default_rng(seed)}
    r = pc.run_pcmciplus(tau_min=0, tau_max=S.TAU_ATLAS, pc_alpha=S.PC_ALPHA, fdr_method=S.FDR_METHOD)
    np.savez_compressed(f, graph=r["graph"].astype("U3"), val=r["val_matrix"].astype("f4"))
    return seed


def compute(name, part):
    """part = "base": one PCMCI+ pass on the full record. part = "boot": bootstrap passes, one
    process each (Tigramite's own joblib bootstrap hung on this machine)."""
    if part == "base":
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI

        series = standardize_by_month(np.load(PROC / f"series_{name}.npy"), MONTHS)
        pc = PCMCI(dataframe=pp.DataFrame(series), cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
        r = pc.run_pcmciplus(tau_min=0, tau_max=S.TAU_ATLAS, pc_alpha=S.PC_ALPHA, fdr_method=S.FDR_METHOD)
        np.savez_compressed(RESULTS / f"atlas_{name}_raw.npz", graph=r["graph"].astype("U3"), val=r["val_matrix"], p=r["p_matrix"])
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        (RESULTS / f"boot_{name}").mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=16) as ex:
            for fu in as_completed([ex.submit(_boot_pass, (name, s)) for s in range(S.N_BOOT)]):
                print("boot pass", fu.result(), flush=True)
    print("done", name, part, flush=True)


def boot_frequency(name, graph, val):
    """Share of bootstrap passes in which each link of the base graph reappears with the same
    sign (and, for lagged links, the same direction)."""
    files = sorted((RESULTS / f"boot_{name}").glob("*.npz")) if (RESULTS / f"boot_{name}").exists() else []
    if not files:
        return None, 0
    hit = np.zeros(graph.shape)
    for f in files:
        z = np.load(f)
        g, v = z["graph"], z["val"]
        same_sign = np.sign(v) == np.sign(val)
        lagged = (g == "-->") & (graph == "-->")
        contemp = (g != "") & (graph != "")
        ok = np.where(np.arange(graph.shape[2])[None, None, :] == 0, contemp, lagged) & same_sign
        hit += ok
    return hit / len(files), len(files)


def main(name="A"):
    ids = node_ids()
    series = standardize_by_month(np.load(PROC / f"series_{name}.npy"), MONTHS)
    res = dict(np.load(RESULTS / f"atlas_{name}_raw.npz"))
    freq, n_boot = boot_frequency(name, res["graph"], res["val"])
    if freq is not None:
        res["boot_freq"], res["boot_graph"] = freq, res["graph"]
    nodes, L = node_table(name)
    links = extract_links(res, nodes, L)
    n = len(links)
    stable = [l for l in links if l["boot"] is None or l["boot"] >= 0.5]
    summ = {
        "decomposition": name, "n_nodes": len(ids), "tau_max": S.TAU_ATLAS, "n_links": n,
        "n_links_stable": len(stable), "n_boot": n_boot,
        "n_lagged": sum(l["lag"] > 0 for l in links), "n_same_month": sum(l["lag"] == 0 for l in links),
        "n_tele": sum(l["tele"] for l in links), "share_tele": sum(l["tele"] for l in links) / max(n, 1),
        "share_tele_stable": sum(l["tele"] for l in stable) / max(len(stable), 1),
        "n_cross_variable": sum(l["cross"] for l in links),
        "decorrelation_km": L,
    }
    summ["H1_supported"] = bool(summ["share_tele"] < 0.5)
    out = {"summary": summ, "links": links}
    if name == "A":
        modes = json.loads((RESULTS / "k2_modes.json").read_text())["A"]
        out["k3"] = k3(series, links, ids, modes)
        out["summary"]["K3_found"] = sum(c["found"] for c in out["k3"])
        out["summary"]["K3_pass"] = bool(out["summary"]["K3_found"] >= 3)
    (RESULTS / f"atlas_{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))
    for c in out.get("k3", []):
        print("  K3", c)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "A"
    part = sys.argv[2] if len(sys.argv) > 2 else "finish"
    if part in ("base", "boot"):
        compute(name, part)
    else:
        main(name)
