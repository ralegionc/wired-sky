"""Kill check K2: are the documented climate modes rediscovered without labels?

For each NOAA index, find the single node (out of all 44) whose series correlates best with
it, and compare that best |r| with the same search run on phase-randomised copies of the
index (same spectrum, no relation to the climate).
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import MONTHS, PROC, RESULTS, YEARS, anomalies  # noqa: E402
from indices import NAMES, load_indices  # noqa: E402
from regions import node_ids  # noqa: E402


def phase_randomise(x, rng, n):
    f = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, (n, f.size))
    ph[:, 0] = 0
    if x.size % 2 == 0:
        ph[:, -1] = 0
    return np.fft.irfft(np.abs(f) * np.exp(1j * ph), n=x.size, axis=1)


def corr_all(series, y):
    s = (series - series.mean(0)) / series.std(0)
    y = (y - y.mean(-1, keepdims=True)) / y.std(-1, keepdims=True)
    return y @ s / s.shape[0]


def evaluate(name, n_null=1000, seed=0):
    rng = np.random.default_rng(seed)
    series = np.load(PROC / f"series_{name}.npy")
    ids = node_ids()
    idx = load_indices()
    rows = []
    for key, raw in idx.items():
        ok = np.where(np.isfinite(raw))[0]
        a, b = ok[0], ok[-1] + 1
        seg = raw[a:b]
        if np.isnan(seg).any():                       # fill isolated gaps
            seg = np.interp(np.arange(seg.size), np.where(np.isfinite(seg))[0], seg[np.isfinite(seg)])
        y = anomalies(seg[:, None], MONTHS[a:b], YEARS[a:b], order=2)[:, 0]
        r = corr_all(series[a:b], y[None])[0]
        k = int(np.argmax(np.abs(r)))
        null = np.abs(corr_all(series[a:b], phase_randomise(y, rng, n_null))).max(1)
        thr = float(np.percentile(null, 99))
        second = np.sort(np.abs(r))[-2]
        rows.append({"index": key, "name": NAMES[key], "node": ids[k], "r": float(r[k]), "abs_r": float(abs(r[k])),
                     "second_best": float(second), "null_p99": thr, "years": f"{YEARS[a]}-{YEARS[b - 1]}",
                     "recovered": bool(abs(r[k]) >= 0.7 and abs(r[k]) > thr)})
    return rows


if __name__ == "__main__":
    out = {}
    for name in ("A", "B"):
        rows = evaluate(name)
        out[name] = rows
        print(f"decomposition {name}")
        for r in rows:
            print(f"  {r['index']:7s} {r['node']:6s} r={r['r']:+.2f}  null99={r['null_p99']:.2f}  {'recovered' if r['recovered'] else '-'}")
        print("  recovered", sum(r["recovered"] for r in rows), "of", len(rows))
    out["K2_pass"] = bool(sum(r["recovered"] for r in out["A"]) >= 8)
    (RESULTS / "k2_modes.json").write_text(json.dumps(out, indent=1))
