"""Parse the NOAA index files into monthly series on the 1940-2024 axis (NaN where missing)."""
from __future__ import annotations

import re

import numpy as np

from common import NT, RAW, Y0, Y1

IDX_DIR = RAW / "indices"
NAMES = {
    "nino34": "Nino 3.4 (ENSO)",
    "pdo": "Pacific Decadal Oscillation",
    "amo": "Atlantic Multidecadal Oscillation",
    "dmi": "Indian Ocean Dipole",
    "nao": "North Atlantic Oscillation",
    "pna": "Pacific/North American",
    "ao": "Arctic Oscillation",
    "aao": "Antarctic Oscillation",
    "wp": "West Pacific",
    "ea": "East Atlantic",
}


def _table(path, skip=0):
    out = np.full(NT, np.nan)
    for line in path.read_text().splitlines()[skip:]:
        parts = line.split()
        if len(parts) != 13 or not re.fullmatch(r"\d{4}", parts[0]):
            continue
        y = int(parts[0])
        if not (Y0 <= y <= Y1):
            continue
        vals = np.array([float(v) for v in parts[1:]])
        vals[(vals < -90) | (vals > 90)] = np.nan
        out[(y - Y0) * 12:(y - Y0) * 12 + 12] = vals
    return out


def _long(path):
    out = np.full(NT, np.nan)
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and re.fullmatch(r"\d{4}", parts[0]):
            y, m = int(parts[0]), int(parts[1])
            if Y0 <= y <= Y1:
                out[(y - Y0) * 12 + m - 1] = float(parts[2])
    return out


def load_indices() -> dict[str, np.ndarray]:
    idx = {}
    for name in NAMES:
        p = IDX_DIR / f"{name}.txt"
        idx[name] = _long(p) if name == "aao" else _table(p)
    return idx


if __name__ == "__main__":
    for k, v in load_indices().items():
        ok = np.isfinite(v)
        first = Y0 + np.argmax(ok) // 12
        print(f"{k:7s} n={ok.sum():4d} from {first}  sd={np.nanstd(v):.2f}")
