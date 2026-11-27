# Wired Sky

Which distant parts of the climate system drive which, has that wiring changed since 1940,
and do climate models and AI weather models reproduce it when they are handed the real
ocean?

This project builds a directed, time-lagged graph of the climate from 85 years of ERA5
reanalysis, then builds the same graph from 86 model runs (8 AI emulators and 11 physical
climate models) and compares them. Every claim was written down as a test that could fail
before the analysis ran ([PLAN.md](PLAN.md)). Several did fail, and they are reported as
failures.

![Atlas of lagged and long-range links](figures/atlas.png)

The poster shows the 17 lagged links and the 69 long-range same-month links that reappear
in at least half of 16 resampled records (134 of all 162 links do). Shaded patches are
the footprints of the 44 regions, and the five that match a published index are named.

**Interactive map: [ralegionc.github.io/wired-sky](https://ralegionc.github.io/wired-sky/)** (or open
`docs/index.html` through a local server, see Reproduce). It opens
on a Pacific-centred world map; a globe and a four-layer view are one click away. Regions
have plain names ("Pressure: Bering Sea", "El Niño (ocean)") in place of codes.

- **Tour.** Six chapters, about two minutes, that fly the camera through the findings.
- **Atlas.** Every link, filtered by range, lag and bootstrap frequency. Click a region
  to paint its pattern.
- **Replay.** The real record, month by month from 1940 to 2024, painted on the map as
  ocean temperature or pressure against normal. An arc lights up when the region at its
  tail is far from normal.
- **Drift.** The same links in twelve sliding 30 year windows.
- **Models.** Each of the 19 models against ERA5, with a filter for ocean and atmosphere
  links only.
- **Four layers.** Any view can be pulled apart into four stacked maps (ocean, rainfall,
  land temperature, pressure) so links between variables read as paths between sheets.

## What came out

**1. At monthly scale the ocean mostly listens.** Of the 32 links in which one region
leads another, 15 are a 500 hPa height pattern leading sea surface temperature (14 of them
by one month), and none is sea surface temperature leading height. The Pacific/North America
pattern leads North Pacific SST, the North Atlantic Oscillation leads North Atlantic SST,
and the Southern Hemisphere height modes lead Southern Ocean SST. Under a second,
unrelated way of defining regions the count is 12 of 39, against 1 the other way. Twelve of those 15
reappear in at least half of 16 resampled records, and they make up 12 of the 17 lagged
links that do. Nobody told the method about Hasselmann's 1976 picture of the ocean
integrating weather noise. It is the largest structure in the graph.

**2. El Nino reaches the mid-latitudes through rainfall, not directly.** The El Nino
region has no direct link to the Pacific/North America height pattern. It is linked to
the central Pacific rainfall region, and that region is linked to the height pattern in
the same month (bootstrap frequency 0.94 and 1.00). That is the textbook mechanism (heating moves, a wave train follows), but
it is a two-step path, so the pre-registered check for a direct link failed (see K3).

**3. Given the real ocean, models have almost no ocean-to-atmosphere wiring, and that is
correct.** Over 1979 to 2014 ERA5 has 28 same-month links between an ocean region and an
atmosphere region. Physical models forced with the observed ocean have 2.2 per run. AI
emulators have 1.7. In reality most of those 28 links are the atmosphere pushing the
ocean. A model whose ocean is prescribed cannot produce them, and should not.

**4. Six of the eight AI emulators did not learn correlation as cause.** This was the
hypothesis I most expected to hold and it did not (H3c). An emulator trained on ERA5 has
seen warm North Pacific water next to a strong Aleutian low thousands of times. It could
have learned to read the atmosphere off the ocean. ACE2.1-ERA5, NeuralGCM (both grids),
ArchesWeather, ArchesWeatherGen and DLESyM do not: they reproduce 0 to 3 percent of
reality's extratropical ocean and atmosphere links, the same as the physical models. On
the whole graph they sit at their own noise floor, and on atmosphere-internal link
strengths they are slightly closer to ERA5 than the physical models (median excess 0.008
against 0.015, p = 0.05).

**5. One generative model did learn it.** cBottle-1.3 has 17 ocean and atmosphere links
per run and reproduces 42 percent of reality's extratropical ones. Its ensemble mean
tracks the real atmosphere at r = 0.56 inside its training years, where a free-running
atmosphere manages about 0.18. In the ten years after training that falls to 0.34 (drop
0.22, 90 percent interval 0.18 to 0.26), so part of it is recall of the training period.
The rest is not: its five members agree with each other at r = 0.8 in both periods,
where members of the six emulators above agree at 0.12 to 0.18. In this model the ocean very
nearly dictates the month's weather. This check was added after seeing the audit and is
labelled post-hoc.

**6. A second generative model has stable wiring that is not the real wiring.** MD-1.5's
members agree with each other (noise floor 0.33, the tightest of all) but sit far from
ERA5 (0.54), and its link strengths are 0.196 from ERA5 against a floor of 0.075. Its
response to the ocean is uncorrelated with the real one (r = 0.02).

**7. Graph distance cannot rank good models in 36 years.** Two members of the same model
share only about half their links (1 - F1 near 0.45). For 14 of 19 models the distance
to ERA5 is inside that spread. The score separates the two outliers above and nothing
else. A longer record or pooled ensembles would be needed to rank the rest.

**8. The wiring has not detectably changed.** Three of 200 links change more than a
stationary climate would produce (false discovery rate 0.1). One is a Southern Ocean link
that is absent before satellites and present after (coefficient -0.03 before 1979, -0.19
after), one is persistence of far-east Pacific SST, one joins two rainfall regions. Only
one of the three keeps changing inside the satellite era, and under the second region
definition none of 192 links passes. That looks like the observing system changing, not
the climate.

**9. Knowing the teleconnection state does not help forecast Quebec.** For area burned,
river discharge (a stand-in for reservoir inflow) and Montreal winter heating degree
days, adding the prior season's ENSO, PDO, NAO/AO and AMO-like regions leaves 90 percent
conformal intervals as wide as before (+7.9, +0.6 and +5.8 percent). Coverage is 0.91
either way.

![The missing wires](figures/wires.png)

One run of each model next to the one run of reality. This is findings 3 to 5 in a
single picture.

![Model audit](figures/audit.png)

## Pre-registered checks and hypotheses

| | Test | Result | Verdict |
|---|---|---|---|
| K0 | Planted network recovered through the full pipeline (precision 0.8, recall 0.7) | First world built: 0.30 and 0.44 (0.32 and 0.55 on the first draw). Separable modes holding half the variance: 0.83 and 1.00. Causal step alone: 0.96 and 0.98 | Failed as first run, passes conditionally |
| K1 | Rebuilt pre-1978 500 hPa height matches truth (r at least 0.98) | r = 0.9992, RMSE 1.6 m on held-out years | Passed |
| K2 | At least 8 of 10 NOAA indices recovered at r of 0.7 or more | 6 of 10 | Failed |
| K3 | At least 3 of 4 textbook links present as direct links | 0 of 4 | Failed |
| K4 | Drift null gives uniform p values on held-out surrogates | KS p = 0.009 (A), 0.62 (B). Rejection rates over 80,000 held-out p values: 4.8 percent at 0.05, 0.97 percent at 0.01 | Failed as written under A, calibrated on the fuller check |
| H1 | Fewer than half of all links are long range | 57 percent (A), 43 percent without rainfall regions, 70 percent (B) | Not supported |
| H3a | AI emulators no further from ERA5 than physical models | Median excess -0.007 against +0.030 (p = 0.66). Same direction under B and on link strengths | Supported, difference not significant |
| H3b | Wiring score is not just mean-state error (rank correlation below 0.5) | 0.30 on graph distance, 0.53 on link strengths | Supported on the pre-registered score, not on the other |
| H3c | AI emulators reproduce more of reality's ocean and atmosphere links than physical models | Median 1 percent for both. One model at 42 percent | Not supported |
| H3d | Model ranking survives a second region definition (rank correlation 0.6) | 0.66 | Supported |
| H4 | At least one link changes beyond a stationary null | 3 of 200 (A), 0 of 192 (B) | Supported under A only, and see finding 8 |
| H5 | Teleconnection state narrows Quebec intervals by 10 percent | +7.9, +0.6, +5.8 percent | Not supported |

What the failed kill checks change:

- **K0.** The causal step is sound. The weak step is turning fields into regions. When
  true modes overlap in space, rotated PCA returns mixtures and a mixture inherits the
  links of both. So an atlas link is a statement about estimated regions, and its
  precision cannot be checked on real data. Rainfall regions hold only 13 percent of
  rainfall variance, which is in the regime where the check fails, so finding 2 rests on
  the weakest nodes in the graph. The model audit compares graphs built on identical
  regions, so it is a relative test and is less exposed.
- **K2.** Six of ten: Nino 3.4 (0.87), Antarctic Oscillation (0.84), NAO and AO (0.79,
  same region), Pacific/North America (0.74), West Pacific (0.73). PDO and East Atlantic
  reach 0.68, the AMO 0.62, the Indian Ocean Dipole 0.40. All ten beat a random series
  with the same spectrum. Nothing is claimed about the dipole or the AMO.
- **K3.** Zero of four as direct links. Post-hoc reading of the graph: the NAO region is
  linked to western European temperature in the same month (+0.40), but my box picked a
  Russian region; El Nino to the Pacific/North America pattern exists as the two-step
  rainfall path; El Nino to Indian Ocean SST was ill-posed, because no separate Indian Ocean region
  exists and the best match to the Indian Ocean box is the El Nino region itself; El Nino to the tropical North Atlantic is
  absent. The claim that the atlas reproduces the textbook list as direct links is
  dropped.

![Method checks](figures/checks.png)

## The audit in full

Distance is 1 - F1 on signed links (lagged atmosphere links and same-month atmosphere
pairs). The noise floor is the same distance between two members of the model. Tracking
is the correlation of the ensemble-mean atmosphere series with ERA5's. The 1979-2014
column is computed inside the audit window, so it can differ by 0.01 from the post-hoc
check in finding 5, which removes the trend over 1979-2024.

| Model | Kind | Distance to ERA5 | Own noise floor | Excess | Atmosphere-only coefficient distance (floor) | Ocean-atmosphere links per run | Tracks reality, 1979-2014 | Tracks reality, 2015-2024 |
|---|---|---|---|---|---|---|---|---|
| ArchesWeather | AI | 0.453 | 0.506 | -0.054 | 0.097 (0.094) | 0.8 | 0.18 | 0.17 |
| ArchesWeatherGen | AI | 0.448 | 0.465 | -0.017 | 0.096 (0.085) | 3.0 | 0.17 | 0.16 |
| NeuralGCM | AI | 0.470 | 0.486 | -0.016 | 0.098 (0.091) | 1.6 | 0.19 | 0.20 |
| NeuralGCM-HRD | AI | 0.465 | 0.478 | -0.013 | 0.099 (0.091) | 1.8 | 0.19 | 0.19 |
| ACE2.1-ERA5 | AI | 0.470 | 0.471 | -0.000 | 0.098 (0.090) | 1.0 | 0.18 | 0.22 |
| DLESyM | AI | 0.462 | 0.430 | +0.032 | 0.096 (0.087) | 1.8 | 0.19 | 0.20 |
| cBottle-1.3 | AI | 0.537 | 0.347 | +0.190 | 0.127 (0.128) | 17.2 | 0.57 | 0.34 |
| MD-1.5 | AI | 0.540 | 0.330 | +0.210 | 0.196 (0.075) | 0.4 | 0.02 | 0.09 |
| FGOALS-f3-L | physical | 0.502 | 0.539 | -0.037 | 0.108 (0.094) | 3.0 | 0.15 | n/a |
| MRI-ESM2-0 | physical | 0.467 | 0.494 | -0.027 | 0.096 (0.090) | 2.0 | 0.16 | n/a |
| GISS-E2-1-G | physical | 0.465 | 0.468 | -0.003 | 0.107 (0.086) | 2.8 | 0.16 | n/a |
| IPSL-CM6A-LR | physical | 0.411 | 0.406 | +0.006 | 0.099 (0.083) | 2.2 | 0.18 | n/a |
| CAMS-CSM1-0 | physical | 0.507 | 0.493 | +0.015 | 0.109 (0.091) | 2.3 | 0.16 | n/a |
| HadGEM3-GC31-LL | physical | 0.456 | 0.426 | +0.030 | 0.097 (0.082) | 2.6 | 0.19 | n/a |
| CanESM5 | physical | 0.487 | 0.456 | +0.031 | 0.096 (0.085) | 1.6 | 0.20 | n/a |
| CESM2-WACCM | physical | 0.473 | 0.441 | +0.032 | 0.098 (0.087) | 2.0 | 0.19 | n/a |
| NESM3 | physical | 0.459 | 0.420 | +0.039 | 0.099 (0.081) | 2.0 | 0.17 | n/a |
| MIROC6 | physical | 0.491 | 0.439 | +0.053 | 0.097 (0.088) | 2.2 | 0.18 | n/a |
| CESM2 | physical | 0.485 | 0.424 | +0.061 | 0.108 (0.083) | 3.0 | 0.16 | n/a |

All eight AI models were trained on ERA5 from 1979 to 2014, the window scored here. They
run free for 46 years with only the ocean given, so they cannot replay the weather, but
the comparison is in-sample for them. AIMIP Phase 1 describes its submissions as
snapshots of models under development, not a ranking, and the versions used are the ones
on the AIMIP store in November 2026.

## How it works

1. **Data.** ERA5 monthly means 1940 to 2024 for sea surface temperature, 500 hPa
   height, 2 m temperature over land and precipitation, read lazily from a public bucket
   and averaged to 2.5 degrees on the fly. About 60 GB is streamed and about 3 GB kept.
   Height before 1978 is not published as a monthly field there, so it is rebuilt from
   sea-level pressure plus temperature and humidity on four pressure levels and
   calibrated against the true field (K1).
2. **Regions.** Per variable, PCA then varimax rotation gives 12 ocean, 14 height, 10
   land temperature and 8 rainfall regions (44 nodes). A second definition (k-means
   regions) is used to test whether conclusions depend on the first.
3. **Graph.** PCMCI+ from the Tigramite library asks, for every pair and every lag up to
   6 months, whether one series still predicts the other after controlling for the rest.
4. **Long range filter.** Per variable, the distance at which neighbouring cells stop
   being correlated (875 to 2125 km). A link counts as long range only if its regions are
   more than twice that apart.
5. **Audit.** Each model run is projected onto the ERA5 regions and goes through the
   same graph discovery. Ocean nodes are the observed ones in every run.
6. **Drift.** Each link is re-estimated in twelve 30 year windows. Its trend is compared
   with 4000 surrogate records generated with fixed wiring.
7. **Quebec.** Ridge regression with jackknife+ conformal intervals, scored on years the
   model never saw, against a trend-only baseline and a permutation test.

## Data sources

| What | Where |
|---|---|
| ERA5 monthly means, 1940 to 2024 | AIMIP bucket at DKRZ, `s3://ai-mip/ERA5/` (anonymous) |
| AI emulator runs (AIMIP Phase 1) | `s3://ai-mip/`: ACE2.1-ERA5, NeuralGCM, NeuralGCM-HRD, ArchesWeather, ArchesWeatherGen, DLESyM, cBottle-1.3, MD-1.5, 5 members each |
| Physical model runs (CMIP6 AMIP) | Pangeo cloud store, `gs://cmip6/`: 11 models, 3 to 5 members each |
| Mode indices | NOAA PSL, CPC and NCEI |
| ERA5 preliminary back extension (independent check) | NCAR RDA d633005 through the OSDF mirror |
| Quebec area burned | National Forestry Database (Canada) |
| River discharge, Montreal heating degree days | Environment and Climate Change Canada, `api.weather.gc.ca` |

Hydro-Quebec does not publish reservoir inflows. The discharge series is a composite of
11 unregulated rivers in northern and eastern Quebec and is a stand-in, not the utility's
own record.

## Reproduce

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -r requirements.txt
```

```bash
.venv/Scripts/python src/run_all.py
```

```bash
.venv/Scripts/python -m pytest -q tests
```

```bash
.venv/Scripts/python -m http.server 8773 --directory docs
```

The full run streams about 60 GB and takes several hours on an 8 core laptop. The two
slow steps are the model downloads and the atlas (one PCMCI+ pass on 44 regions takes
about 30 minutes; the bootstrap is 16 of them). `python src/run_all.py analysis` skips
the downloads.

## Limits

- "Causal" here means predictive after controlling for the other measured regions. The
  stratosphere, the deep ocean and anything faster than a month are not in the graph.
  Atmospheric bridges cross the planet in days, so at one month per step they appear as
  same-month links whose direction the data cannot give. 130 of the 162 atlas links are
  of that kind.
- Two ERA5 productions disagree with each other south of 20S before satellites (anomaly
  correlation 0.87, RMSE 20 m, in 1955, 1965 and 1975) while agreeing to 0.997 north of
  20N. Southern Hemisphere links before 1979 should not be trusted, and the one clear
  drifting link is exactly such a link.
- 85 years hold about 20 independent El Nino events. The audit window holds about 9.
- Prescribed-ocean runs remove ocean feedback by design, so nothing here tests ocean to
  ocean wiring in coupled models.
- The bootstrap is 16 passes, not the 100 planned (see addendum 2), so link frequencies
  come in steps of 1/16.

## Prior work

Causal network evaluation of climate models was introduced by Nowack, Runge, Eyring and
Haigh (2020) on CMIP5 sea-level pressure. Teleconnections in ACE2 and NeuralGCM have been
evaluated with pattern metrics (Baxter et al. 2026; the AIMIP Phase 1 paper; the
PMP-style framework of arXiv 2604.06567). Two searches on 2026-11-12 found no causal
graph audit of AI emulators. That is a search result, not proof of absence.

- [Nowack et al. 2020, Nature Communications](https://www.nature.com/articles/s41467-020-15195-y)
- [AIMIP Phase 1, arXiv 2605.06944](https://arxiv.org/abs/2605.06944) and [the AIMIP repository](https://github.com/ai2cm/AIMIP)
- [Baxter et al. 2026, arXiv 2510.04466](https://arxiv.org/abs/2510.04466)
- [PMP-inspired evaluation framework, arXiv 2604.06567](https://arxiv.org/abs/2604.06567)
- [Tigramite](https://github.com/jakobrunge/tigramite)

## Layout

```
PLAN.md            pre-registration and two dated addenda
src/               fetch_*.py, build_z500.py, regions.py, modes.py, causal.py, atlas.py,
                   audit.py, memorise.py, drift.py, quebec.py, summary.py, figures.py,
                   export_web.py, k0_synthetic.py, run_all.py
tests/             8 tests on regridding, HEALPix geometry, rotation, link bookkeeping
results/           one JSON per stage, summary.json with every verdict
figures/           atlas, wires, modes, audit, drift, quebec, checks
docs/              the interactive map (index.html) and its data (about 6 MB, including the monthly fields for replay)
```
