"""Quebec outcome series for layer 5.

- Area burned: National Forestry Database, Quebec total by year (1990 onward).
- Inflow proxy: ECCC hydrometric archive, monthly mean discharge of unregulated rivers in
  northern and eastern Quebec. Hydro-Quebec does not publish reservoir inflows, so this is a
  stand-in for natural inflow to the same region, not the utility's own series.
- Heating demand: heating degree days at Montreal stations (ECCC monthly summaries).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import RAW  # noqa: E402

Q = RAW / "quebec"
Q.mkdir(exist_ok=True)
API = "https://api.weather.gc.ca/collections/"
# long-record rivers without large dams or diversions upstream of the gauge
RIVERS = {
    "02UC002": "Moisie", "02VC001": "Romaine", "02WB003": "Natashquan", "02XC001": "Petit Mecatina",
    "03MB002": "Baleine", "03MD001": "George", "03ED001": "Grande riviere de la Baleine",
    "02RD003": "Mistassini", "02RF001": "Ashuapmushuan", "03AC004": "Harricana", "02VB004": "Magpie",
    "03BD002": "Waswanipi", "03JB001": "Feuilles", "03HA001": "Arnaud",
}
STATIONS = {"7025280": "Montreal McGill", "7027320": "Montreal St-Hubert", "702S006": "Montreal Trudeau"}


def items(collection, **params):
    out, offset = [], 0
    while True:
        for attempt in range(4):
            try:
                r = requests.get(API + collection + "/items", params={"f": "json", "limit": 1000, "offset": offset, **params}, timeout=90)
                r.raise_for_status()
                feats = r.json()["features"]
                break
            except Exception:
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"{collection} {params}")
        out += [f["properties"] for f in feats]
        if len(feats) < 1000:
            return out
        offset += 1000


def main():
    if not (Q / "nfd_area_by_cause.csv").exists():
        url = "http://nfdp.ccfm.org/download/data/csv/NFD%20-%20Area%20burned%20by%20cause%20class%20-%20EN%20FR.csv"
        (Q / "nfd_area_by_cause.csv").write_bytes(requests.get(url, timeout=90).content)
    df = pd.read_csv(Q / "nfd_area_by_cause.csv", encoding="latin-1")
    df.columns = [c.replace("﻿", "").replace("ï»¿", "") for c in df.columns]
    qc = df[df["ISO"] == "QC"].groupby(df.columns[0])["Area (hectares)"].sum()
    qc.index.name = "year"
    qc.rename("area_ha").to_csv(Q / "area_burned_qc.csv")
    print("area burned", qc.index.min(), qc.index.max(), len(qc), flush=True)

    rows = []
    for sid, name in RIVERS.items():
        it = items("hydrometric-monthly-mean", STATION_NUMBER=sid)
        d = [(p["DATE"], p["MONTHLY_MEAN_DISCHARGE"]) for p in it if p["MONTHLY_MEAN_DISCHARGE"] is not None]
        print(f"  {sid} {name}: {len(d)} months {d[0][0] if d else ''}..{d[-1][0] if d else ''}", flush=True)
        rows += [{"station": sid, "river": name, "date": a, "q": b} for a, b in d]
    pd.DataFrame(rows).to_csv(Q / "discharge_monthly.csv", index=False)

    rows = []
    for cid, name in STATIONS.items():
        it = items("climate-monthly", CLIMATE_IDENTIFIER=cid)
        d = [(p["LOCAL_DATE"], p["HEATING_DEGREE_DAYS"], p["MEAN_TEMPERATURE"], p.get("DAYS_WITH_VALID_MEAN_TEMP")) for p in it]
        print(f"  {cid} {name}: {len(d)} months", flush=True)
        rows += [{"station": cid, "name": name, "date": a, "hdd": b, "tmean": c, "ndays": n} for a, b, c, n in d]
    pd.DataFrame(rows).to_csv(Q / "montreal_monthly.csv", index=False)
    (Q / "SOURCES.json").write_text(json.dumps({"rivers": RIVERS, "stations": STATIONS,
                                               "area": "National Forestry Database, area burned by cause class"}, indent=1))


if __name__ == "__main__":
    main()
