"""Run every stage in order. Each stage skips work whose output already exists.

    python src/run_all.py            # everything (several hours, about 60 GB streamed, 3 GB kept)
    python src/run_all.py analysis   # skip the downloads
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
FETCH = [["fetch_era5.py"], ["build_z500.py", "independent"], ["fetch_models.py", "all"], ["fetch_quebec.py"]]
ANALYSIS = [["k0_synthetic.py"], ["build_z500.py"], ["regions.py"], ["modes.py"], ["atlas.py", "A", "base"], ["atlas.py", "A", "boot"], ["atlas.py", "A"], ["atlas.py", "B", "base"], ["atlas.py", "B"],
            ["audit.py"], ["drift.py", "A"], ["drift.py", "B"], ["quebec.py"], ["summary.py"], ["figures.py"], ["export_web.py"]]

if __name__ == "__main__":
    stages = ANALYSIS if sys.argv[1:] == ["analysis"] else FETCH + ANALYSIS
    for st in stages:
        print(">>>", " ".join(st), flush=True)
        subprocess.run([sys.executable, "-u", str(SRC / st[0]), *st[1:]], check=True)
