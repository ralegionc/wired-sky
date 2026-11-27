"""Static figures (dark poster style) from the result files."""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.io.shapereader as shp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cartopy.feature import ShapelyFeature  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import FIGS, RESULTS  # noqa: E402
from regions import LONG, node_ids  # noqa: E402

BG, INK, DIM, GRID = "#05070d", "#e6edf7", "#8ea0bb", "#1c2a44"
COL = {"sst": "#3ec6ff", "zg": "#c9a6ff", "t2m": "#ffb454", "pr": "#5fe3a1"}
POS, NEG, AI, PHY = "#ffb454", "#5ec8ff", "#ff7ab6", "#7fd1ff"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": GRID, "xtick.color": DIM, "ytick.color": DIM,
                     "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})


def J(name):
    return json.loads((RESULTS / name).read_text())


def title(fig, head, sub, y=0.965):
    fig.text(0.04, y, head, fontsize=19, fontweight="bold", family="DejaVu Serif", va="top")
    import textwrap
    width = int(fig.get_figwidth() * 11.5)
    fig.text(0.04, y - 0.05, chr(10).join(textwrap.wrap(sub, width)), fontsize=10.5, color=DIM, va="top", linespacing=1.35)


def land(ax):
    f = shp.natural_earth(resolution="110m", category="physical", name="land")
    ax.add_feature(ShapelyFeature(shp.Reader(f).geometries(), ccrs.PlateCarree(), facecolor="#0c1424", edgecolor="#2f4468", linewidth=0.5))


def closest_lobes(a, b):
    """Two-lobed regions: draw the link between the pair of lobes that are nearest each other."""
    from common import great_circle_km
    la = [(a["lat"], a["lon"])] + ([(a["lat2"], a["lon2"])] if a.get("lat2") is not None else [])
    lb = [(b["lat"], b["lon"])] + ([(b["lat2"], b["lon2"])] if b.get("lat2") is not None else [])
    u, v = min(((x, y) for x in la for y in lb), key=lambda t: great_circle_km(t[0][0], t[0][1], t[1][0], t[1][1]))
    return {"lat": u[0], "lon": u[1]}, {"lat": v[0], "lon": v[1]}


def fig_atlas():
    a, nodes = J("atlas_A.json"), J("nodes.json")["nodes"]
    s = a["summary"]
    fig = plt.figure(figsize=(15, 8.9))
    ax = fig.add_axes([0.02, 0.085, 0.96, 0.77], projection=ccrs.Robinson(central_longitude=-150))
    ax.set_global()
    ax.spines["geo"].set_edgecolor("#2a3d5e")
    ax.set_facecolor("#060a13")
    f = shp.natural_earth(resolution="110m", category="physical", name="land")
    ax.add_feature(ShapelyFeature(shp.Reader(f).geometries(), ccrs.PlateCarree(), facecolor="#131d33", edgecolor="#3d5684", linewidth=0.5))
    geo = ccrs.Geodetic()
    P = {n["id"]: n["A"] for n in nodes}
    # soft footprint of every region: where its pattern is at least 55 and 75 percent of its peak
    from cartopy.util import add_cyclic_point
    from common import LAT, LON
    from regions import load as load_regions
    dec = load_regions("A")
    for n in nodes:
        pat = dec[n["var"]]["pattern"][n["k"]]
        pat = pat / np.abs(pat).max()
        cyc, lon_c = add_cyclic_point(pat, coord=LON)
        for lev, al in ((0.55, 0.10), (0.75, 0.13)):
            ax.contourf(lon_c, LAT, cyc, levels=[lev, 1.01], colors=[COL[n["var"]]], alpha=al, transform=ccrs.PlateCarree(), zorder=2)
    shown = [l for l in a["links"] if (l["tele"] or l["lag"] > 0) and (l["boot"] is None or l["boot"] >= 0.5)]
    for l in sorted(shown, key=lambda l: (l["lag"] > 0, abs(l["val"]))):
        p, q = closest_lobes(P[l["src"]], P[l["dst"]])
        c = POS if l["val"] > 0 else NEG
        xy = dict(transform=geo, color=c, solid_capstyle="round")
        if l["lag"] == 0:
            ax.plot([p["lon"], q["lon"]], [p["lat"], q["lat"]], lw=0.7 + 1.8 * min(1, abs(l["val"]) * 2), alpha=0.62, ls=(0, (1, 2.2)), **xy)
        else:
            for lw, al in ((7, 0.07), (3.4, 0.16), (1.5 + 2.5 * min(1, abs(l["val"]) * 3), 0.95)):
                ax.plot([p["lon"], q["lon"]], [p["lat"], q["lat"]], lw=lw, alpha=al, **xy)
    for n in nodes:
        p = n["A"]
        for sz, al in ((260, 0.08), (110, 0.18), (26, 1.0)):
            ax.scatter(p["lon"], p["lat"], s=sz, color=COL[n["var"]], alpha=al, transform=ccrs.PlateCarree(), zorder=5, linewidths=0)
        if p.get("lat2") is not None:
            ax.scatter(p["lon2"], p["lat2"], s=14, facecolors="none", edgecolors=COL[n["var"]], transform=ccrs.PlateCarree(), zorder=5, linewidths=0.9)
    # name the regions that match a published index
    import matplotlib.patheffects as pe
    short = {"nino34": "El Niño", "aao": "Antarctic Oscillation", "nao": "North Atlantic Oscillation", "ao": "Arctic Oscillation",
             "pna": "Pacific / North America", "wp": "West Pacific"}
    named = {}
    for r in J("k2_modes.json")["A"]:
        if r["recovered"] and r["index"] in short:
            named.setdefault(r["node"], []).append(short[r["index"]])
    for nid, names in named.items():
        p = P[nid]
        lab = "North Atlantic / Arctic Oscillation" if len(names) > 1 else names[0]
        ax.annotate(lab, xy=(p["lon"], p["lat"]), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax), xytext=(9, 9), textcoords="offset points",
                    fontsize=9.5, color="#f2f5fb", zorder=8, fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=3, foreground="#05070d")])
    nl = sum(l["lag"] > 0 for l in shown)
    boot = f" Every link shown reappears in at least half of {s['n_boot']} resampled records." if s.get("n_boot") else ""
    title(fig, "Wired Sky: who leads whom in the climate, 1940 to 2024",
          f"Solid ({nl}): one region leads the other by 1 to 6 months. Dotted ({len(shown) - nl}): same-month links between regions "
          f"farther apart than local correlation explains, direction unresolved.{boot}")
    ax2 = fig.add_axes([0.05, 0.14, 0.17, 0.15])
    km = np.array([l["km"] for l in a["links"]]) / 1000
    tele = np.array([l["tele"] for l in a["links"]])
    bins = np.arange(0, 20.1, 1)
    ax2.hist(km[~tele], bins=bins, color="#56678a", label="local")
    ax2.hist(km[tele], bins=bins, color="#e6edf7", alpha=0.9, label="long range")
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.set_xlabel("distance between regions (1000 km)", fontsize=8.5)
    ax2.set_title(f"{100 * s['share_tele']:.0f}% of all {s['n_links']} links are long range", fontsize=9.5, loc="left", color=INK)
    ax2.tick_params(labelsize=8)
    ax2.legend(fontsize=8)
    ax2.patch.set_alpha(0.75)
    x = 0.05
    for v in COL:
        fig.text(x, 0.035, "●", color=COL[v], fontsize=13, va="center")
        fig.text(x + 0.013, 0.035, LONG[v], color=DIM, fontsize=10, va="center")
        x += 0.026 + 0.0058 * len(LONG[v])
    for c, lab in ((POS, "move together"), (NEG, "move in opposition")):
        fig.text(x + 0.012, 0.035, "━━", color=c, fontsize=10, va="center")
        fig.text(x + 0.037, 0.035, lab, color=DIM, fontsize=10, va="center")
        x += 0.045 + 0.0056 * len(lab)
    fig.text(x + 0.02, 0.035, "○ second lobe of a region", color=DIM, fontsize=10, va="center")
    fig.savefig(FIGS / "atlas.png", dpi=170)
    plt.close(fig)


def ocean_links():
    """Same-month links between an ocean region and an atmosphere region, for ERA5 and for every
    model run, 1979-2014. Built from the cached audit graphs when they are on disk, otherwise
    read from the saved copy."""
    out = RESULTS / "ocean_links.json"
    if (RESULTS / "audit").exists() and any((RESULTS / "audit").glob("A__*.npz")):
        from audit import AVARS, N_SST, get, inventory
        from causal import link_sets
        from fetch_models import AIMIP

        ids = node_ids(AVARS)

        def pairs(model, member):
            g, v, _ = get("A", model, member)
            return sorted((ids[i], ids[j], s) for i, j, s in link_sets(g, v, N_SST)["contemp_sst_atm"])

        data = {"era5": pairs("ERA5", "obs"), "models": {}}
        for model, mem in inventory().items():
            runs = [pairs(model, m) for m in mem]
            data["models"][model] = {"kind": "AI" if model in AIMIP else "physical", "members": len(mem),
                                     "per_run": sum(len(r) for r in runs) / len(mem), "runs": runs}
        out.write_text(json.dumps(data))
    return json.loads(out.read_text())


def fig_wires():
    d, nodes = ocean_links(), J("nodes.json")["nodes"]
    P = {n["id"]: n["A"] for n in nodes}
    V = {n["id"]: n["var"] for n in nodes}
    real = {(a, b, s) for a, b, s in d["era5"]}
    order = [("ERA5 (reality)", None)]
    for kind in ("AI", "physical"):
        order += sorted(((m, v) for m, v in d["models"].items() if v["kind"] == kind), key=lambda t: -t[1]["per_run"])
    fig = plt.figure(figsize=(16, 9.6))
    f = shp.natural_earth(resolution="110m", category="physical", name="land")
    geoms = list(shp.Reader(f).geometries())
    geo = ccrs.Geodetic()
    GOLD = "#ffd166"
    for k, (name, v) in enumerate(order):
        r, c = divmod(k, 5)
        ax = fig.add_axes([0.012 + c * 0.197, 0.64 - r * 0.205, 0.19, 0.17], projection=ccrs.Robinson(central_longitude=-150))
        ax.set_global()
        ax.set_facecolor("#060a13")
        ax.spines["geo"].set_edgecolor("#e6edf7" if v is None else "#22314e")
        ax.spines["geo"].set_linewidth(1.2 if v is None else 0.6)
        ax.add_feature(ShapelyFeature(geoms, ccrs.PlateCarree(), facecolor="#111a2e", edgecolor="#2c3f63", linewidth=0.3))
        if v is None:
            links, col = d["era5"], "#e6edf7"
            sub, tc = f"{len(links)} links", "#e6edf7"
        else:
            links = v["runs"][0]
            col = tc = AI if v["kind"] == "AI" else PHY
            sub = f"{len(links)} link{'' if len(links) == 1 else 's'} (average {v['per_run']:.1f})"
        ends = set()
        for a, b, s in links:
            p, q = closest_lobes(P[a], P[b])
            hit = v is not None and (a, b, s) in real
            for lw, al in ((4.5, 0.12), (1.5, 0.95)):
                ax.plot([p["lon"], q["lon"]], [p["lat"], q["lat"]], transform=geo, color=GOLD if hit else col, lw=lw, alpha=al, solid_capstyle="round")
            ends |= {(p["lon"], p["lat"], V[a]), (q["lon"], q["lat"], V[b])}
        for lon, lat, var in ends:
            ax.scatter(lon, lat, s=9, color=COL[var], transform=ccrs.PlateCarree(), zorder=5, linewidths=0)
        ax.set_title(name, fontsize=10.5, color=tc, loc="left", pad=3, fontweight="bold")
        ax.text(1.0, 1.035, sub, transform=ax.transAxes, ha="right", fontsize=8.5, color=DIM)
    med = lambda kind: np.median([v["per_run"] for v in d["models"].values() if v["kind"] == kind])  # noqa: E731
    title(fig, "The missing wires: same-month links between an ocean region and the atmosphere, 1979 to 2014",
          f"Reality is one run of the climate and has {len(d['era5'])}. Each model panel shows one run made with the real ocean, with the average over its runs in brackets. Physical models (blue) have "
          f"{med('physical'):.1f} per run and AI emulators (pink) {med('AI'):.1f}, and that is correct, because in reality most of these links are the "
          "atmosphere driving the ocean. One AI model is wired like reality for the wrong reason. Gold: the link also exists in reality.")
    fig.savefig(FIGS / "wires.png", dpi=170)
    plt.close(fig)


def fig_modes():
    k = J("k2_modes.json")
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.3, right=0.96, top=0.8, bottom=0.12)
    rows = sorted(k["A"], key=lambda r: r["abs_r"])
    B = {r["index"]: r for r in k["B"]}
    for i, r in enumerate(rows):
        ax.barh(i, r["abs_r"], color="#e6edf7" if r["recovered"] else "#56647f", height=0.62)
        ax.plot([r["null_p99"]] * 2, [i - 0.38, i + 0.38], color="#ff5d73", lw=2)
        ax.scatter(B[r["index"]]["abs_r"], i, s=46, facecolors="none", edgecolors="#ffd166", zorder=4, linewidths=1.4)
        ax.text(max(r["abs_r"], B[r["index"]]["abs_r"]) + 0.02, i, f"{r['abs_r']:.2f}  {r['node']}", va="center", fontsize=9, color=INK if r["recovered"] else DIM)
    ax.axvline(0.7, color=DIM, ls="--", lw=1)
    ax.text(0.7, len(rows) - 0.35, " pre-registered bar", color=DIM, fontsize=8.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["name"] for r in rows])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("best correlation between any one discovered region and the published index")
    n = sum(r["recovered"] for r in rows)
    title(fig, f"Known modes found without labels: {n} of 10",
          "Bars: rotated-PCA regions. Rings: k-means regions. Red ticks: 99th percentile for a random series with the same spectrum.", y=0.97)
    fig.savefig(FIGS / "modes.png", dpi=170)
    plt.close(fig)


def fig_audit():
    au = J("audit.json")
    mem = {r["model"]: r for r in J("memorise.json")}
    rows = sorted(au["A"]["models"], key=lambda r: r["f1_excess"])
    ref = au["A"]["era5"]
    y = np.arange(len(rows))
    cols = [AI if r["kind"] == "AI" else PHY for r in rows]
    fig = plt.figure(figsize=(16, 7.8))
    ax = fig.add_axes([0.125, 0.09, 0.3, 0.68])
    for i, r in enumerate(rows):
        ax.plot([r["f1_self"], r["f1_cross"]], [i, i], color=cols[i], lw=2.2, alpha=0.8)
        ax.scatter(r["f1_self"], i, s=46, facecolors=BG, edgecolors=cols[i], zorder=3, linewidths=1.5)
        ax.scatter(r["f1_cross"], i, s=60, color=cols[i], zorder=3)
        ax.text(max(r["f1_cross"], r["f1_self"]) + 0.007, i, f"{r['f1_excess']:+.2f}", va="center", fontsize=8.5, color=DIM)
    ax.set_yticks(y)
    ax.set_yticklabels([r["model"] for r in rows])
    for lab, c in zip(ax.get_yticklabels(), cols):
        lab.set_color(c)
    ax.set_xlabel("graph distance (1 - F1 on signed links)")
    ax.set_title("1  Whole graph\n○ member to member (noise floor)   ● member to ERA5", fontsize=10, loc="left", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlim(0.3, 0.6)
    ax2 = fig.add_axes([0.47, 0.09, 0.22, 0.68])
    ax2.barh(y, [r["n_contemp_sst_atm"] for r in rows], color=cols, height=0.62)
    ax2.axvline(ref["by_category"]["contemp_sst_atm"], color=INK, lw=1.4, ls="--")
    ax2.text(ref["by_category"]["contemp_sst_atm"] - 0.6, len(rows) - 2.2, "ERA5", ha="right", fontsize=9.5)
    ax2.set_yticks([])
    ax2.set_xlabel("same-month ocean and atmosphere links per run")
    ax2.set_title("2  Ocean to atmosphere wiring\nreality has links that a prescribed ocean cannot make", fontsize=10, loc="left", color=INK)
    ax2.grid(axis="x", color=GRID, lw=0.6)
    ax3 = fig.add_axes([0.73, 0.09, 0.24, 0.68])
    for i, r in enumerate(rows):
        ax3.barh(i, r["forced_r_mean"], color=cols[i], height=0.62, alpha=0.9)
        if r["model"] in mem:
            ax3.scatter(mem[r["model"]]["r_test_2015_2024"], i, s=60, marker="D", facecolors=BG, edgecolors=INK, linewidths=1.4, zorder=4)
    ax3.set_yticks([])
    ax3.set_xlabel("correlation of ensemble mean with the real atmosphere")
    ax3.set_title("3  Tracking reality\nbars 1979-2014 (training years)   ◇ 2015-2024 (unseen)", fontsize=10, loc="left", color=INK)
    ax3.grid(axis="x", color=GRID, lw=0.6)
    for a in (ax, ax2, ax3):
        a.set_ylim(-0.7, len(rows) - 0.3)
    ai = np.median([r["f1_excess"] for r in rows if r["kind"] == "AI"])
    ph = np.median([r["f1_excess"] for r in rows if r["kind"] == "physical"])
    title(fig, "Do models get the wiring right? 8 AI emulators and 11 physical models, same ocean, 1979 to 2014",
          f"Pink: AI emulators (AIMIP Phase 1). Blue: physical models (CMIP6 AMIP). Median distance beyond the model's own noise floor: AI {ai:+.3f}, physical {ph:+.3f}.")
    fig.savefig(FIGS / "audit.png", dpi=170)
    plt.close(fig)


def fig_drift():
    d = J("drift_A.json")
    L, s = d["links"], d["summary"]
    fig = plt.figure(figsize=(14, 6.4))
    ax = fig.add_axes([0.06, 0.12, 0.3, 0.66])
    p = np.sort([l["p"] for l in L])
    ax.plot((np.arange(p.size) + 0.5) / p.size, p, color="#e6edf7", lw=1.8)
    ax.plot([0, 1], [0, 1], color=DIM, ls="--", lw=1)
    ax.set_xlabel("expected p value if nothing changed")
    ax.set_ylabel("observed p value")
    ax.set_title(f"{s['n_p_below_0.05']} links below 0.05, {s['expected_by_chance']:.0f} expected by chance", fontsize=10, loc="left")
    top = sorted(L, key=lambda l: l["p"])[:6]
    x = np.arange(len(s["windows"]))
    for k, l in enumerate(top):
        a = fig.add_axes([0.43 + 0.19 * (k % 3), 0.5 - 0.4 * (k // 3), 0.16, 0.28])
        v = np.array(l["by_window"])
        c0 = v.mean()
        half = x - x.mean()
        a.fill_between(x, c0 + l["ci90_null"][0] * half * 0.5, c0 + l["ci90_null"][1] * half * 0.5, color="#40506e", alpha=0.5, lw=0)
        a.plot(x, v, color=POS if l["slope_per_decade"] > 0 else NEG, lw=2, marker="o", ms=3)
        a.axhline(0, color=GRID, lw=0.8)
        a.set_xticks([0, len(x) - 1])
        a.set_xticklabels([s["windows"][0][:4], s["windows"][-1][-4:]], fontsize=8)
        a.tick_params(labelsize=8)
        a.set_title(f"{l['src']} → {l['dst']}, lag {l['lag']}   p = {l['p']:.4f}{'  ✓' if l['fdr10'] else ''}", fontsize=8.5, loc="left", color=INK)
    title(fig, f"Is the wiring changing? {s['n_fdr10']} of {s['n_links']} links beat a stationary climate",
          "Left: p values of the trend in every link across 30 year windows, against surrogate records with fixed wiring. "
          "Right: the six strongest candidates; grey fans are the 90% range of trends that fixed wiring produces.")
    fig.savefig(FIGS / "drift.png", dpi=170)
    plt.close(fig)


def fig_quebec():
    q = J("quebec.json")["outcomes"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    fig.subplots_adjust(left=0.05, right=0.985, top=0.74, bottom=0.11, wspace=0.2)
    for ax, r in zip(axes, q):
        s = r["series"]
        yr = np.array(s["year"])
        ax.fill_between(yr, s["lo_base"], s["hi_base"], color="#56647f", alpha=0.45, lw=0, label="trend only")
        ax.plot(yr, s["lo_tele"], color=POS, lw=1.1)
        ax.plot(yr, s["hi_tele"], color=POS, lw=1.1, label="with teleconnection state")
        ax.scatter(yr, s["y"], s=14, color=INK, zorder=3)
        ax.set_title(r["label"], fontsize=9.5, loc="left")
        ax.set_xlabel(f"coverage {r['baseline']['coverage']:.2f} → {r['teleconnection']['coverage']:.2f},   "
                      f"interval width {r['width_change_pct']:+.1f}%  (permutation p = {r['perm_p_width']:.2f})", fontsize=9, color=DIM)
        ax.grid(color=GRID, lw=0.5)
    axes[0].legend(fontsize=8.5, loc="upper left")
    title(fig, "Quebec: knowing the teleconnection state does not narrow the forecast",
          "90% conformal intervals for years the model never saw. Grey band: trend only. Orange lines: trend plus prior-season ENSO, PDO, NAO/AO and AMO-like regions.", y=0.96)
    fig.savefig(FIGS / "quebec.png", dpi=170)
    plt.close(fig)


def fig_checks():
    k0, k1 = J("k0_synthetic.json"), J("k1_z500_rebuild.json")
    kept = J("nodes.json")["variance_kept"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.74, bottom=0.13, wspace=0.25)
    ax = axes[0]
    for sep, c, lab in ((True, "#e6edf7", "separable modes"), (False, "#ff5d73", "overlapping modes")):
        t = sorted([r for r in k0["table"] if r["separated"] == sep], key=lambda r: r["variance_kept"])
        ax.plot([r["variance_kept"] for r in t], [r["precision"] for r in t], color=c, marker="o", lw=2, label=f"precision, {lab}")
        ax.plot([r["variance_kept"] for r in t], [r["recall"] for r in t], color=c, marker="s", lw=1.2, ls=":", label=f"recall, {lab}")
    ax.axhline(0.8, color=DIM, ls="--", lw=1)
    for v, c in COL.items():
        ax.axvline(kept[v], color=c, lw=1, alpha=0.8)
        ax.text(kept[v], 1.03, v, color=c, fontsize=8.5, ha="center")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("share of field variance held by the modes")
    ax.set_title("Planted network: links recovered through the full pipeline", fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(color=GRID, lw=0.5)
    ax = axes[1]
    labs = ["held-out years\n2002-2024", "1978 seam", "north of 20N\n(1955, 65, 75)", "tropics", "south of 20S"]
    vals = [k1["anomaly_corr_median"], k1["seam_1978_anomaly_pattern_corr"], k1["independent_north_of_20N"]["anomaly_pattern_corr"],
            k1["independent_tropics"]["anomaly_pattern_corr"], k1["independent_south_of_20S"]["anomaly_pattern_corr"]]
    ax.bar(range(5), vals, color=["#e6edf7", "#e6edf7", "#7fd1ff", "#7fd1ff", "#ff5d73"], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("anomaly correlation with a reference field")
    ax.set_title("Rebuilt 500 hPa height: white against truth, colours against a second ERA5 run", fontsize=9.5, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)
    title(fig, "Two checks on the method", "Left: the causal step is only as good as the regions it is given. Right: the rebuilt height field is accurate; "
          "before satellites the Southern Hemisphere itself is uncertain.", y=0.96)
    fig.savefig(FIGS / "checks.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["atlas", "wires", "modes", "audit", "drift", "quebec", "checks"]
    for w in which:
        try:
            globals()[f"fig_{w}"]()
            print("ok", w)
        except FileNotFoundError as e:
            print("skip", w, e)
