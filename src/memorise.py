"""Post-hoc check (not pre-registered): does any emulator track the real atmosphere more
closely than a prescribed ocean allows, and if so, does that survive outside its training years?

Every AIMIP model was trained on ERA5 1979-2014 and then run to 2024 with only the SST given.
For each model the ensemble-mean node series is correlated with ERA5's own, separately for the
training window and for 2015-2024. A free-running atmosphere can only share the SST-forced
part with reality, so the correlation should be modest and the same in both windows.
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from audit import AVARS, N_SST, inventory  # noqa: E402
from common import MONTHS, RESULTS, YEARS, standardize_by_month, tindex  # noqa: E402
from fetch_models import AIMIP, load  # noqa: E402
from regions import era5_raw, node_ids, project  # noqa: E402
from regions import load as load_regions  # noqa: E402

T0, T1 = tindex(1979, 1), tindex(2024, 12) + 1
SPLIT = tindex(2015, 1) - T0


def series(dec, model, member):
    mo, yr = MONTHS[T0:T1], YEARS[T0:T1]
    f = {"sst": era5_raw("sst")[T0:T1]}
    if model == "ERA5":
        f["zg"], f["t2m"] = era5_raw("zg")[T0:T1], era5_raw("t2m")[T0:T1]
    else:
        f["zg"], f["t2m"] = load(model, member, "zg")[0], load(model, member, "tas")[0]
    return standardize_by_month(project(dec, f, mo, yr, AVARS), mo)[:, N_SST:]


def main():
    dec = load_regions("A")
    ids = node_ids(AVARS)[N_SST:]
    xe = series(dec, "ERA5", "obs")
    inv = {m: v for m, v in inventory().items() if m in AIMIP}
    rng = np.random.default_rng(0)
    rows = []
    for model, mem in inv.items():
        X = np.array([series(dec, model, m) for m in mem])
        ens = X.mean(0)
        r = lambda a, b: np.array([np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(a.shape[1])])  # noqa: E731
        r_in, r_out = r(ens[:SPLIT], xe[:SPLIT]), r(ens[SPLIT:], xe[SPLIT:])
        # a second realisation of the same model stands in for reality: what a perfect model would score
        perfect_in = np.mean([r(np.delete(X, i, 0).mean(0)[:SPLIT], X[i, :SPLIT]) for i in range(len(mem))], axis=0)
        perfect_out = np.mean([r(np.delete(X, i, 0).mean(0)[SPLIT:], X[i, SPLIT:]) for i in range(len(mem))], axis=0)
        boot = [np.mean(d[rng.integers(0, d.size, d.size)]) for d in [r_in - r_out] for _ in range(2000)]
        rows.append({"model": model, "members": len(mem),
                     "r_train_1979_2014": float(r_in.mean()), "r_test_2015_2024": float(r_out.mean()),
                     "drop": float((r_in - r_out).mean()), "drop_ci90": [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))],
                     "member_vs_rest_train": float(perfect_in.mean()), "member_vs_rest_test": float(perfect_out.mean()),
                     "by_node_train": dict(zip(ids, np.round(r_in, 3).tolist())), "by_node_test": dict(zip(ids, np.round(r_out, 3).tolist()))})
    (RESULTS / "memorise.json").write_text(json.dumps(rows, indent=1))
    print(f"{'model':18s} r(ens, ERA5) train  test   drop [90% CI]        r(ens-1, own member) train  test")
    for r in sorted(rows, key=lambda r: -r["r_train_1979_2014"]):
        print(f"{r['model']:18s}        {r['r_train_1979_2014']:.2f}      {r['r_test_2015_2024']:.2f}   {r['drop']:+.2f} [{r['drop_ci90'][0]:+.2f}, {r['drop_ci90'][1]:+.2f}]"
              f"                 {r['member_vs_rest_train']:.2f}   {r['member_vs_rest_test']:.2f}")


if __name__ == "__main__":
    main()
