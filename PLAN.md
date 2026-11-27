# Wired Sky: pre-registered plan

Written 2026-11-12, before any analysis output existed. Data downloads had started; no
decomposition, graph or score had been computed. Changes after this point go in dated
addenda at the bottom, never by editing the text above them.

## Question

Which distant regions of the climate system drive which, has that wiring changed since
1940, and do physical climate models and AI weather models reproduce it when they are
given the same ocean?

## Data (all public, read lazily, nothing above about 3 GB kept on disk)

| Layer | Source | Notes |
|---|---|---|
| Reanalysis | ERA5 monthly means 1940-2024, 0.25 degree, from the AIMIP bucket at DKRZ (`s3://ai-mip/ERA5/mon/`) | SST, 2 m temperature, precipitation, sea-level pressure, T and q on pressure levels |
| 500 hPa height | 1978-2024 from the 1 degree ERA5 reference in the same bucket. 1940-1977 is not published there as a monthly field, so it is rebuilt from sea-level pressure plus T and q at 1000, 850, 700, 500 hPa (hypsometric equation) and calibrated per cell on 1979-2024 | Subject to kill check K1 |
| Ground truth | NOAA CPC / PSL / NCEI monthly index series | Nino 3.4, PDO, AMO, DMI, NAO, PNA, AO, AAO, WP, EA |
| Physical models | CMIP6 `amip` (prescribed observed SST, 1979-2014) from the Pangeo cloud store, up to 3 members per model | Same experiment design as the AI runs |
| AI models | AIMIP Phase 1 (`s3://ai-mip/`): 46 year AMIP-style runs, 5 members each, from ACE2.1-ERA5, NeuralGCM, NeuralGCM-HRD, ArchesWeather, ArchesWeatherGen, DLESyM, cBottle-1.3, MD-1.5 | Trained on ERA5 1979-2014 |
| Quebec | Area burned (National Forestry Database), river discharge (ECCC hydrometric archive, unregulated northern rivers as an inflow proxy), heating degree days (ECCC Montreal) | Hydro-Quebec does not publish reservoir inflows, so the discharge series is a stand-in and is labelled as one |

Everything is put on one 2.5 degree grid (72 x 144) by conservative averaging. Time step
is one month. Atmospheric bridges are faster than a month, so they will show up as
same-month links whose direction the data cannot settle. That is a stated limit, not
something the method fixes.

## Method, fixed in advance

1. **Anomalies.** Per cell and calendar month, remove a quadratic trend over the record.
   The same filter is applied to every index series before comparison.
2. **Regions, decomposition A.** PCA then varimax rotation, per variable, area weighted:
   12 SST modes (ice-free ocean, 60S-65N), 14 height modes (global), 10 land temperature
   modes (60S-75N), 8 precipitation modes (50S-60N). 44 nodes. Temperature and
   precipitation are standardised per cell first; SST and height are not.
3. **Regions, decomposition B.** k-means clustering of grid cells on their anomaly time
   series into the same number of contiguous-ish regions per variable; node series are
   area-weighted regional means. Every headline number is recomputed under B.
4. **Causal discovery.** PCMCI+ (Tigramite), partial correlation test, node series
   standardised per calendar month. Atlas: tau_max 6 months, 1940-2024. Audit: tau_max 4,
   1979-2014, identical settings for ERA5 and every model run. `pc_alpha` 0.01.
5. **Teleconnection filter.** For each variable, the decorrelation length L is the
   distance at which mean cell-to-cell correlation falls below 1/e. A link counts as a
   teleconnection only if the two regions' centres are more than 2 L apart (larger L of
   the two).
6. **Model audit.** Model fields are projected onto the ERA5 region definitions. SST
   nodes are the observed ones in every run, and are not allowed to have atmospheric
   parents. Scored links: lagged SST to atmosphere, lagged atmosphere to atmosphere,
   same-month atmosphere pairs. Same-month SST and atmosphere pairs are reported
   separately because their direction is ambiguous in reality and fixed in AMIP runs.
   - Discrete distance: D = 1 - F1 over signed links.
   - Continuous distance: take the ERA5 parent sets, re-estimate the standardised
     coefficients inside each run, RMS difference from the ERA5 coefficients.
   - Noise floor: ERA5 is one realisation. For a perfect model, the distance from a member
     to ERA5 equals the distance between two members. **Wiring excess** = mean distance
     (member, ERA5) minus mean distance (member, other member of the same model).
7. **Drift.** For every link in the 1940-2024 graph, the coefficient is re-estimated in
   30 year windows stepped 5 years. The test statistic is the slope across windows. The
   null is 500 surrogate records from a stationary linear model fitted to the full record.
8. **Quebec.** Ridge regression of each detrended outcome on the prior-season values of
   the nodes matched to Nino 3.4, PDO, NAO, AO and AMO, with jackknife+ conformal
   intervals at 90 percent, compared with a climatology-only conformal interval.

## Kill checks (the pipeline must pass these or the claim is dropped)

- **K0, planted network.** A synthetic field with known modes and known lagged links is
  pushed through the full pipeline (decomposition, then PCMCI+). Required: precision
  at least 0.8 and recall at least 0.7 for planted links.
- **K1, rebuilt 500 hPa height.** Calibrated on 1979-2001, tested on 2002-2024: median
  cell anomaly correlation with the true field at least 0.98, and the rebuilt series must
  match an independent ERA5 file for sampled years between 1950 and 1977. If it fails,
  height nodes are used from 1978 only and the 1940-1977 atlas is SST, temperature and
  precipitation only.
- **K2, known modes.** An index counts as recovered if the best single node has
  |r| at least 0.7 and beats the 99th percentile of the same search run on 1000
  phase-randomised copies of the index. Required: at least 8 of 10 recovered under A.
- **K3, textbook links.** At least 3 of these 4 must be in the atlas with the right sign
  and bootstrap frequency of 0.5 or more: ENSO SST to a Pacific/North America height
  mode; ENSO SST to Indian Ocean SST at 2 to 6 months; ENSO SST to tropical North
  Atlantic SST at 2 to 6 months; North Atlantic height mode to European temperature at
  0 to 1 months.
- **K4, drift null is calibrated.** On held-out surrogates the drift p-values must be
  uniform (KS test p above 0.05).

## Hypotheses

- **H1 (atlas).** Most links that survive are local. Fewer than half of all significant
  links pass the 2 L teleconnection filter.
- **H3a (AI versus physics).** The median wiring excess of the AI emulators is no larger
  than that of the CMIP6 AMIP models. Fails if the AI median is larger.
- **H3b (wiring is not mean state).** Across all models, the rank correlation between
  mean-state error (climatological RMSE of height, temperature and precipitation) and
  wiring excess is below 0.5 in absolute value. Fails if it is 0.5 or more, which would
  mean the graph score adds little to what a standard score already says.
- **H3c (correlation learned as cause).** In ERA5 some same-month links between
  extratropical SST and the atmosphere are the atmosphere driving the ocean. A physical
  AMIP model cannot reproduce those, because its ocean is prescribed. An emulator trained
  on ERA5 can, by reading the atmosphere's own footprint back out of the SST. Prediction:
  AI emulators reproduce a larger share of ERA5's same-month extratropical SST and
  atmosphere links than physical AMIP models do. Fails if the share is equal or smaller.
- **H3d (robustness).** Model rankings under decompositions A and B have a rank
  correlation of at least 0.6. If not, rankings are reported as decomposition dependent.
- **H4 (drift).** At least one link changes more than the stationary null allows at a
  false discovery rate of 0.1. With about 20 independent ENSO events this may well fail;
  the result is reported with intervals either way.
- **H5 (Quebec).** For at least one of the three outcomes, conditioning on teleconnection
  state narrows the 90 percent conformal interval by 10 percent or more while keeping
  empirical coverage within 7 points of nominal.

## Known limits, stated before the results

- "Causal" means predictive after conditioning on the measured nodes. The stratosphere,
  the deep ocean and anything faster than a month are unobserved here.
- The AI emulators were trained on ERA5 over the same 1979-2014 window used for scoring.
  They run free for 46 years with only the SST given, so they cannot replay the weather,
  but the comparison is still in-sample for them and out-of-sample for nobody.
- ERA5 before 1979 has no satellites behind it, and the Southern Hemisphere is the
  weakest part.
- AMIP runs remove ocean feedback by construction, so this audit says nothing about
  ocean to ocean wiring in coupled models.

## Addenda

### Addendum 1, 2026-11-13, before any real-data graph was computed

**Data as found.**
- The native ERA5 monthly files in the AIMIP bucket cover 1940-2024 for SST, 2 m
  temperature, precipitation, sea-level pressure, and T and q on 8 pressure levels. All
  ERA5 inputs therefore come from one production. Height at 500 hPa before 1978 is
  rebuilt as planned.
- Two AI models (ArchesWeather, ArchesWeatherGen) publish no precipitation. The audit
  therefore uses 36 nodes: 12 SST (observed), 14 height, 10 land temperature.
  Precipitation stays in the atlas only.
- Audit set: 8 AI emulators (5 members each) and 11 CMIP6 AMIP models with at least 3
  members (CAMS-CSM1-0, CanESM5, CESM2, CESM2-WACCM, FGOALS-f3-L, GISS-E2-1-G,
  HadGEM3-GC31-LL, IPSL-CM6A-LR, MIROC6, MRI-ESM2-0, NESM3; up to 5 members, one
  physics family each). 86 runs.
- DLESyM is on a HEALPix grid whose face orientation is not written in the file. All 8
  orientations were tried against the ERA5 temperature climatology; one scores 0.997,
  the next best 0.965, and that one is used.
- Quebec: the area-burned table starts in 1990 (35 usable years). Heating degree days
  are a three-station Montreal composite (McGill, St-Hubert, Trudeau) chained through
  overlaps.

**K1 passed.** Held-out anomaly correlation 0.9992 (median cell), RMSE 1.6 m against an
anomaly SD of 29 m. The 1978 seam, never used in fitting, has RMSE 1.8 m. Against three
years of an independent ERA5 production (the preliminary back extension: 1955, 1965,
1975) the rebuilt field agrees north of 20N (pattern correlation 0.997, RMSE 3 m) and
disagrees south of 20S (0.87, RMSE 20 m). Since the rebuild is accurate where both
productions are constrained, the southern gap is two reanalyses disagreeing with each
other before satellites. It confirms the stated limit and is not a rebuild error.

**K0 failed as first run, and passes only conditionally.** The plan did not say what the
synthetic world should look like. The first one built (12 modes placed anywhere, lobes
free to overlap, noise as strong as the signal) gave precision 0.32 and recall 0.55.
Diagnosis, all on synthetic data:
- PCMCI+ on the true mode series: precision 0.96, recall 0.98. The causal step is sound.
- Benjamini-Hochberg correction changed nothing at alpha 0.01, so the false links are
  not chance rejections. They come from the region step: when lobes overlap, rotated
  PCA returns mixtures of modes, and a mixture inherits the links of both.
- With modes on a lattice (separable) and about half the field variance in the modes:
  precision 0.82, recall 1.00, a pass. With separable modes holding 20 to 27 percent of
  variance: precision 0.47 to 0.61, a fail.

Consequences, adopted now:
1. Settings stay as pre-registered (alpha 0.01, no correction).
2. An atlas link is a statement about estimated regions. Its precision is bounded by how
   separable the regions are, which cannot be checked on real data.
3. ERA5 modes keep 50 percent (SST), 61 percent (height), 44 percent (land temperature)
   and 13 percent (precipitation) of field variance. Precipitation is in the regime where
   K0 fails. Atlas counts are reported with and without precipitation nodes, and no claim
   rests on a precipitation link.
4. The audit compares graphs built on identical region definitions, so region mixing is
   common to ERA5 and every model. The audit is a relative test and is less exposed.

**K2 failed.** 6 of 10 indices are recovered at |r| of 0.7 or more under A (Nino 3.4
0.87, AAO 0.84, NAO 0.79, AO 0.79, PNA 0.74, WP 0.73). PDO and EA reach 0.68, AMO 0.62,
the Indian Ocean Dipole 0.40. All ten beat the phase-randomised null by a wide margin.
The decomposition is not retuned. The claim "the known modes are rediscovered without
labels" is replaced by "six of ten". The Indian Ocean Dipole and the AMO are not
represented by any single node, so nothing is claimed about them. NAO and AO map to the
same node, as do Nino 3.4 and the dipole index. The Quebec predictors are therefore four
nodes, not five.

**H5 not supported.** Run before the graphs because it depends only on node series.
Interval width changes by +7.9 percent (area burned), +0.6 percent (river discharge) and
+0.3 percent (heating degree days) when teleconnection state is added. Coverage stays at
0.90 to 0.91 in every case.

### Addendum 2, 2026-11-13, after the graphs were computed

Deviations from the plan, each with its reason.

1. **Bootstrap count.** One PCMCI+ pass on 44 regions and 1020 months takes about 30
   minutes on this laptop, and Tigramite's built-in parallel bootstrap hung. Bootstrap
   passes are run one per process, 16 instead of 100. A link's frequency is the share of
   passes in which it reappears with the same sign (and direction, if lagged).
2. **Noise floor for the continuous distance.** The ERA5 coefficients are fitted on
   links chosen because they were significant in ERA5, which inflates them (winner's
   curse). A member-to-member distance on those same links has no such inflation, so it
   is not a fair floor. The floor now treats each member in turn as the observation:
   select its own links, fit them in that member and in every other member. This raised
   the floor from about 0.07 to about 0.09. The discrete F1 distance is symmetric and
   needed no change.
3. **Ocean and atmosphere coefficients split.** ERA5's same-month ocean and atmosphere
   links partly reflect the atmosphere driving the ocean, which a prescribed-ocean run
   cannot have. The continuous distance is therefore reported for atmosphere-internal
   coefficients and ocean-parent coefficients separately.
4. **Drift null size.** The first run used 500 surrogates. Its smallest possible p value
   (0.002) could never clear Benjamini-Hochberg at 0.1 over 200 links (needs 0.0005), so
   the test could not have rejected anything. It was rerun with 4000 surrogates, in
   batched form. The 500-surrogate result (0 links) is superseded for that reason only.
5. **K4 reported two ways.** The pre-registered statistic (KS test on one random link
   per held-out surrogate, 400 draws) gave p = 0.009 under A and 0.62 under B. Added:
   the false positive rate over every link of every held-out surrogate (80,000 p
   values), which is 4.8 percent at 0.05 and 0.97 percent at 0.01, and the false alarm
   share of the whole FDR procedure, 9.5 percent against a nominal 10.
6. **Heating degree days.** Station months with missing days had short totals (three
   winters looked 30 percent too mild). Months with at least 20 valid days are now
   scaled to full length and the rest dropped. H5 was rerun: +7.9, +0.6 and +5.8
   percent. The verdict did not change.
7. **Post-hoc analysis, not pre-registered.** `memorise.py` compares how closely each AI
   model's ensemble mean tracks the real atmosphere inside its training years (1979-2014)
   and after them (2015-2024). It was added after the audit showed one model tracking
   reality at r = 0.57 where the others sit near 0.18.

Verdicts on the remaining checks are in the README. K3 failed as written (0 of 4 direct
links), and the README says what the graph shows instead, labelled as post-hoc reading.

### Addendum 3, 2026-11-13, bootstrap results

The 16 bootstrap passes finished after the README was first written. 134 of 162 atlas
links reappear in at least half of them (median frequency 0.84). Of the 32 lagged links
17 do, and 12 of those 17 are a height pattern leading SST. No verdict changed: K3 stays
at 0 of 4, and the long-range share among stable links is 54 percent (H1 still not
supported).
