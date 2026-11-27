"""Collect every kill check and hypothesis verdict into results/summary.json."""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402


def J(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def audit_block(rows):
    ai = [r for r in rows if r["kind"] == "AI"]
    ph = [r for r in rows if r["kind"] == "physical"]
    med = lambda rs, k: float(np.median([r[k] for r in rs]))  # noqa: E731
    out = {}
    for k in ("f1_excess", "f1pair_excess", "coef_excess", "f1_cross", "f1_self", "coef_cross", "coef_self",
              "share_contemp_extratropical", "share_contemp_tropical", "forced_r_mean", "member_r_mean", "n_links", "mean_state",
              "coef_atm_excess", "coef_atm_cross", "coef_atm_self", "n_contemp_sst_atm", "n_lagged_sst_atm", "ocean_coef_ratio"):
        out[k] = {"AI_median": med(ai, k), "physical_median": med(ph, k),
                  "mannwhitney_p": float(stats.mannwhitneyu([r[k] for r in ai], [r[k] for r in ph]).pvalue)}
    out["n_indistinguishable_f1"] = {"AI": sum(r["indistinguishable_f1"] for r in ai), "physical": sum(r["indistinguishable_f1"] for r in ph),
                                     "of": [len(ai), len(ph)]}
    out["n_indistinguishable_coef"] = {"AI": sum(r["indistinguishable_coef"] for r in ai), "physical": sum(r["indistinguishable_coef"] for r in ph)}
    x = [r["mean_state"] for r in rows]
    for k in ("f1_excess", "coef_excess"):
        rho, p = stats.spearmanr(x, [r[k] for r in rows])
        out[f"spearman_mean_state_vs_{k}"] = {"rho": float(rho), "p": float(p)}
    out["ranking"] = [r["model"] for r in sorted(rows, key=lambda r: r["f1_excess"])]
    out["ranking_coef"] = [r["model"] for r in sorted(rows, key=lambda r: r["coef_excess"])]
    return out


def main():
    S = {}
    k0, k1, k2 = J("k0_synthetic.json"), J("k1_z500_rebuild.json"), J("k2_modes.json")
    S["K0"] = {"pass_as_first_run": k0.get("K0_pass_as_first_run"), "pass_separable_half_variance": k0.get("K0_pass_separable_half_variance"),
               "table": k0.get("table")}
    S["K1"] = {"pass": k1["K1_pass"], "anomaly_corr_median": k1["anomaly_corr_median"], "rmse_m": k1["rmse_m_area_mean"]}
    S["K2"] = {"pass": k2["K2_pass"], "recovered_A": sum(r["recovered"] for r in k2["A"]), "recovered_B": sum(r["recovered"] for r in k2["B"])}
    for name in ("A", "B"):
        a = J(f"atlas_{name}.json")
        if a:
            s = a["summary"]
            links = a["links"]
            nopr = [l for l in links if not (l["src"].startswith("pr") or l["dst"].startswith("pr"))]
            S[f"atlas_{name}"] = {**s, "n_links_without_precip": len(nopr),
                                  "share_tele_without_precip": sum(l["tele"] for l in nopr) / max(len(nopr), 1),
                                  "median_km": float(np.median([l["km"] for l in links])),
                                  "k3": a.get("k3")}
    au = J("audit.json")
    if au:
        for name in ("A", "B"):
            S[f"audit_{name}"] = {"era5": au[name]["era5"], **audit_block(au[name]["models"])}
        ea = {r["model"]: r["f1_excess"] for r in au["A"]["models"]}
        eb = {r["model"]: r["f1_excess"] for r in au["B"]["models"]}
        rho, p = stats.spearmanr([ea[m] for m in ea], [eb[m] for m in ea])
        ca = {r["model"]: r["coef_excess"] for r in au["A"]["models"]}
        cb = {r["model"]: r["coef_excess"] for r in au["B"]["models"]}
        rho_c, p_c = stats.spearmanr([ca[m] for m in ca], [cb[m] for m in ca])
        A = S["audit_A"]
        S["H3a"] = {"supported": bool(A["f1_excess"]["AI_median"] <= A["f1_excess"]["physical_median"]),
                    "AI_median_excess": A["f1_excess"]["AI_median"], "physical_median_excess": A["f1_excess"]["physical_median"],
                    "same_direction_under_B": bool(S["audit_B"]["f1_excess"]["AI_median"] <= S["audit_B"]["f1_excess"]["physical_median"]),
                    "same_direction_continuous": bool(A["coef_excess"]["AI_median"] <= A["coef_excess"]["physical_median"])}
        r = A["spearman_mean_state_vs_f1_excess"]
        S["H3b"] = {"supported": bool(abs(r["rho"]) < 0.5), **r, "continuous": A["spearman_mean_state_vs_coef_excess"]}
        c = A["share_contemp_extratropical"]
        S["H3c"] = {"supported": bool(c["AI_median"] > c["physical_median"]), **c, "n_reference_links": A["era5"]["n_contemp_extratropical"],
                    "tropical": A["share_contemp_tropical"]}
        S["H3d"] = {"supported": bool(rho >= 0.6), "rho_f1": float(rho), "p": float(p), "rho_coef": float(rho_c)}
    for name in ("A", "B"):
        d = J(f"drift_{name}.json")
        if d:
            S[f"drift_{name}"] = d["summary"]
    q = J("quebec.json")
    if q:
        S["H5"] = {"supported": q["H5_supported"], "outcomes": [{k: r[k] for k in ("outcome", "n_years", "width_change_pct", "perm_p_width", "rmse_change_pct")}
                                                                 | {"coverage": [r["baseline"]["coverage"], r["teleconnection"]["coverage"]]} for r in q["outcomes"]]}
    (RESULTS / "summary.json").write_text(json.dumps(S, indent=1))
    show = {k: v for k, v in S.items() if k[0] in "KH"}
    print(json.dumps(show, indent=1)[:6000])


if __name__ == "__main__":
    main()
