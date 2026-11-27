"""Write docs/data/wired.json for the globe."""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from audit import AVARS, N_SST, inventory  # noqa: E402
from common import DOCS, RESULTS  # noqa: E402
from fetch_models import AIMIP  # noqa: E402
from regions import LONG, VARS, load, node_ids  # noqa: E402


def graph_links(g, v, n_sst):
    """(i, j, lag) -> value for the links the audit talks about (no ocean to ocean links)."""
    n, _, T = g.shape
    out = {}
    for i in range(n):
        for j in range(n):
            if i == j or (i < n_sst and j < n_sst):
                continue
            for tau in range(T):
                if g[i, j, tau] == "":
                    continue
                if tau == 0:
                    a, b = (i, j) if (i < n_sst or (j >= n_sst and i < j)) else (j, i)
                    out[(a, b, 0)] = float(v[i, j, 0])
                elif g[i, j, tau] == "-->":
                    out[(i, j, tau)] = float(v[i, j, tau])
    return out


WORD = {"sst": "Ocean", "zg": "Pressure", "t2m": "Land", "pr": "Rain"}
SHORT = {"Nino 3.4 (ENSO)": "El Niño", "North Atlantic Oscillation": "North Atlantic Oscillation", "Arctic Oscillation": None,
         "Antarctic Oscillation": "Antarctic Oscillation", "Pacific/North American": "Pacific / North America pattern",
         "West Pacific": "West Pacific pattern"}


def place(lat, lon, var):
    """A plain name for where a region sits. lon is 0..360. Ocean regions only get sea names."""
    w = lon if lon <= 180 else lon - 360          # -180..180
    if lat >= 76:
        return "Arctic"
    if lat <= -72:
        return "Antarctica"
    if var != "sst":
        land = [
            (60, 76, -60, -15, "Greenland"), (55, 72, 4, 30, "Scandinavia"), (36, 72, -12, 15, "western Europe"),
            (36, 55, 15, 30, "eastern Europe"), (45, 76, 30, 60, "western Russia"), (48, 76, 60, 145, "Siberia"),
            (20, 48, 95, 145, "East Asia"), (5, 35, 60, 95, "South Asia"), (-12, 12, 95, 150, "Indonesia"),
            (12, 38, -18, 35, "North Africa"), (12, 45, 35, 60, "Middle East"), (-12, 12, 28, 52, "East Africa"),
            (-12, 12, -18, 28, "central Africa"), (-36, -12, 8, 50, "southern Africa"), (-40, -10, 112, 155, "Australia"),
            (55, 76, -170, -140, "Alaska"), (48, 76, -140, -95, "western Canada"), (48, 76, -95, -52, "eastern Canada"),
            (25, 48, -125, -102, "western United States"), (25, 48, -102, -68, "eastern United States"),
            (-20, 12, -80, -50, "Amazon"), (-25, 5, -50, -34, "eastern Brazil"), (-56, -20, -76, -40, "southern South America"),
            (-72, -55, -75, -50, "Antarctic Peninsula"),
        ]
        for a, b, c, d, name in land:
            if a <= lat <= b and c <= w <= d:
                return name
    if lat <= -45:
        if 150 <= lon < 185:
            return "south of New Zealand"
        if 185 <= lon < 214 and lat <= -55:
            return "Ross Sea"
        if 232 <= lon < 262 and lat <= -55:
            return "Amundsen Sea"
        side = "Pacific" if 150 <= lon <= 290 else ("Atlantic" if lon > 290 or lon < 20 else "Indian Ocean")
        return f"Southern Ocean ({side} side)"
    if 120 <= lon <= 290 and not (lon > 262 and lat > 12):
        if lat >= 50:
            return "Bering Sea" if lon < 205 else "Gulf of Alaska"
        if lat >= 22:
            if lon < 150 and lat < 32:
                return "Philippine Sea"
            if lon < 180:
                return "northwest Pacific"
            if lon < 215:
                return "central North Pacific" if lat >= 33 else "around Hawaii"
            return "northeast Pacific"
        if lat > -12:
            return ("western tropical Pacific" if lon < 160 else "central tropical Pacific" if lon < 215
                    else "eastern tropical Pacific" if lon < 255 else "far eastern tropical Pacific")
        return "southwest Pacific" if lon < 215 else "southeast Pacific"
    if lon > 262 or lon < 20:
        if lat >= 48:
            return "far North Atlantic"
        if lat >= 20:
            return "North Atlantic"
        if lat > -18:
            return "tropical Atlantic"
        return "South Atlantic"
    return "Indian Ocean" if lat > -30 else "southern Indian Ocean"


def node_names(nodes):
    """name: 'Pressure: Bering Sea'. short: map label for the regions that match a published index."""
    seen = {}
    for n in nodes:
        n["short"] = None
        if n["label"]:
            first = n["label"].split(" / ")[0]
            n["short"] = SHORT.get(first, first)
            n["name"] = f"{n['short']} ({WORD[n['var']].lower()})"
            continue
        base = f"{WORD[n['var']]}: {place(n['lat'], n['lon'], n['var'])}"
        seen[base] = seen.get(base, 0) + 1
        n["name"] = base if seen[base] == 1 else f"{base} {seen[base]}"
    return nodes


def export_play():
    """Monthly anomaly fields on a 5 degree grid and the 44 region series, as int8 files the
    globe can replay. Row 0 is the southernmost latitude band."""
    import warnings

    from common import MONTHS, NT, PROC, YEARS, anomalies, standardize_by_month
    from regions import era5_raw

    layers = {"sst": ("Ocean temperature", 3.0, "K", "warmer", "cooler"),
              "zg": ("Pressure pattern", 150.0, "m", "higher", "lower")}
    meta = {}
    for var, (label, vmax, unit, hi, lo) in layers.items():
        an = anomalies(era5_raw(var), MONTHS, YEARS, order=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = np.nanmean(an.reshape(NT, 36, 2, 72, 2), axis=(2, 4))
        q = np.clip(np.round(np.nan_to_num(c) / vmax * 127), -127, 127).astype(np.int8)
        (DOCS / "data" / f"field_{var}.bin").write_bytes(q.tobytes())
        meta[var] = {"file": f"field_{var}.bin", "label": label, "max": vmax, "unit": unit, "hi": hi, "lo": lo}
    s = standardize_by_month(np.load(PROC / "series_A.npy"), MONTHS)
    (DOCS / "data" / "series.bin").write_bytes(np.clip(np.round(s * 40), -127, 127).astype(np.int8).tobytes())
    return {"nt": int(NT), "y0": 1940, "layers": meta, "series_scale": 40}


def story_facts(atlas, audit_rows, drift):
    """The numbers quoted in the guided tour, taken from the result files so they cannot drift."""
    L = atlas["links"]
    lag = [l for l in L if l["lag"] > 0]
    stable = [l for l in lag if l["boot"] is None or l["boot"] >= 0.5]
    zs = lambda ls: sum(l["src"].startswith("zg") and l["dst"].startswith("sst") for l in ls)  # noqa: E731
    sz = lambda ls: sum(l["src"].startswith("sst") and l["dst"].startswith("zg") for l in ls)  # noqa: E731
    boot = lambda a, b: next((l["boot"] for l in L if {l["src"], l["dst"]} == {a, b}), None)  # noqa: E731
    summ = json.loads((RESULTS / "summary.json").read_text())
    mem = {r["model"]: r for r in json.loads((RESULTS / "memorise.json").read_text())}
    cb = audit_rows.get("cBottle-1.3", {})
    others = [r["r_train_1979_2014"] for m, r in mem.items() if m not in ("cBottle-1.3", "MD-1.5")]
    dB = json.loads((RESULTS / "drift_B.json").read_text())["summary"]
    A = summ["audit_A"]
    return {"n_links": len(L), "n_lagged": len(lag), "n_zg_sst": zs(lag), "n_sst_zg": sz(lag),
            "n_lagged_stable": len(stable), "n_zg_sst_stable": zs(stable), "n_boot": atlas["summary"].get("n_boot", 0),
            "boot_enso_rain": boot("sst01", "pr01"), "boot_rain_pna": boot("pr01", "zg04"),
            "era5_ocean_links": A["era5"]["by_category"]["contemp_sst_atm"],
            "ai_ocean_med": A["n_contemp_sst_atm"]["AI_median"], "phys_ocean_med": A["n_contemp_sst_atm"]["physical_median"],
            "cb_ocean": cb.get("n_contemp_sst_atm"), "cb_share": cb.get("share_contemp_extratropical"),
            "cb_r_train": mem.get("cBottle-1.3", {}).get("r_train_1979_2014"), "cb_r_test": mem.get("cBottle-1.3", {}).get("r_test_2015_2024"),
            "other_r": float(np.mean(others)) if others else None,
            "drift_n": drift["summary"]["n_fdr10"], "drift_m": drift["summary"]["n_links"],
            "driftB_n": dB["n_fdr10"], "driftB_m": dB["n_links"]}


def main():
    ids = node_ids()
    meta = json.loads((RESULTS / "nodes.json").read_text())
    modes = json.loads((RESULTS / "k2_modes.json").read_text())["A"]
    label = {}
    for r in modes:
        if r["recovered"]:
            label.setdefault(r["node"], []).append(r["name"])
    nodes = []
    for nd in meta["nodes"]:
        a = nd["A"]
        nodes.append({"id": nd["id"], "var": nd["var"], "lat": round(a["lat"], 2), "lon": round(a["lon"], 2),
                      "lat2": None if a["lat2"] is None else round(a["lat2"], 2),
                      "lon2": None if a["lon2"] is None else round(a["lon2"], 2),
                      "evr": round(a["evr"], 4), "label": " / ".join(label.get(nd["id"], [])) or None})
    node_names(nodes)
    dec = load("A")
    patterns = {}
    for var in VARS:
        p = dec[var]["pattern"]
        p = p.reshape(p.shape[0], 36, 2, 72, 2).mean((2, 4))
        for k in range(p.shape[0]):
            patterns[f"{var}{k + 1:02d}"] = np.round(100 * p[k] / np.abs(p[k]).max()).astype(int).ravel().tolist()

    atlas = json.loads((RESULTS / "atlas_A.json").read_text())
    alinks = [{"s": l["i"], "d": l["j"], "lag": l["lag"], "val": round(l["val"], 3), "boot": l["boot"],
               "km": round(l["km"]), "tele": l["tele"]} for l in atlas["links"]]
    tele = {(l["src"], l["dst"], l["lag"]): l["tele"] for l in atlas["links"]}
    km = {(l["src"], l["dst"], l["lag"]): l["km"] for l in atlas["links"]}

    drift = json.loads((RESULTS / "drift_A.json").read_text())
    wl = []
    for r in drift["links"]:
        key = (r["src"], r["dst"], r["lag"])
        wl.append({"s": ids.index(r["src"]), "d": ids.index(r["dst"]), "lag": r["lag"], "vals": [round(v, 3) for v in r["by_window"]],
                   "slope": round(r["slope_per_decade"], 4), "p": round(r["p"], 4), "fdr": r["fdr10"],
                   "tele": bool(tele.get(key, False)), "km": round(km.get(key, 0))})

    aids = node_ids(AVARS)
    full = [ids.index(i) for i in aids]
    audit = json.loads((RESULTS / "audit.json").read_text())["A"]
    rows = {r["model"]: r for r in audit["models"]}
    z = np.load(RESULTS / "audit" / "A__ERA5__obs.npz")
    e5 = graph_links(z["graph"], z["val"], N_SST)
    era5 = [{"s": full[i], "d": full[j], "lag": t, "val": round(v, 3)} for (i, j, t), v in e5.items()]
    models = {}
    for model, mem in inventory().items():
        acc = {}
        for m in mem:
            zz = np.load(RESULTS / "audit" / f"A__{model}__{m}.npz")
            for k, v in graph_links(zz["graph"], zz["val"], N_SST).items():
                acc.setdefault(k, []).append(v)
        links = [{"s": full[i], "d": full[j], "lag": t, "val": round(float(np.mean(v)), 3), "share": round(len(v) / len(mem), 2)}
                 for (i, j, t), v in acc.items() if len(v) / len(mem) >= 0.5]
        r = rows[model]
        models[model] = {"kind": "AI" if model in AIMIP else "physical", "members": len(mem), "links": links,
                         "f1_cross": r["f1_cross"], "f1_self": r["f1_self"], "f1_excess": r["f1_excess"],
                         "n_ocean": round(r["n_contemp_sst_atm"], 1)}
    from common import great_circle_km

    def lobes(n):
        return [(n["lat"], n["lon"])] + ([(n["lat2"], n["lon2"])] if n["lat2"] is not None else [])

    for group in (alinks, wl, era5, *[m["links"] for m in models.values()]):
        for l in group:                      # which lobe of each region the arc should start and end on
            cand = [(great_circle_km(u[0], u[1], v[0], v[1]), i, j) for i, u in enumerate(lobes(nodes[l["s"]])) for j, v in enumerate(lobes(nodes[l["d"]]))]
            _, l["pa"], l["pb"] = min(cand)
    out = {"vars": {v: LONG[v] for v in VARS}, "nodes": nodes, "patterns": patterns,
           "atlas": {"summary": atlas["summary"], "links": alinks},
           "windows": {"labels": drift["summary"]["windows"], "summary": drift["summary"], "links": wl},
           "audit": {"era5": era5, "models": models},
           "play": export_play(), "facts": story_facts(atlas, rows, drift)}
    p = DOCS / "data" / "wired.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", p, round(p.stat().st_size / 1e3), "KB;", len(alinks), "atlas links,", len(era5), "audit links")


if __name__ == "__main__":
    main()
