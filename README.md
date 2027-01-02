# stardust-sai-forcing

Code, records and reproduction scripts for

> Kushnir, D. et al. (2026), *A dedicated solar-occultation satellite for monitoring stratospheric aerosol
> injection, Part 2: from measured extinction to radiative forcing and stratospheric heating*, Atmos. Chem.
> Phys. (in preparation).

Part 1 (the satellite design and its detection thresholds) is in the companion repository
`stardust-sai-monitor`.

The paper converts the extinction that a solar-occultation instrument measures into the top-of-atmosphere
forcing and the stratospheric heating of an injected aerosol layer, and validates the conversion against
MODTRAN and against a two-dimensional model sweep. Every number, table and figure of the paper traces to a
script in `scripts/` and to a stored record. This repository ships the scripts, the records, and a driver
that reruns the steps and compares the result with the records.

## What can be regenerated here

Not every step can be rerun from public material. The repository separates three cases.

| Case | Records | How they are obtained here |
|---|---|---|
| Steps that need nothing outside this repository (joins, error budget, tables, four figures) | `records/reference/` | rerun by `python reproduce.py` in seconds and compared |
| The particle calculation and the multi-channel conditioning | `records/reference/` | rerun by `python reproduce.py --tier particle` (about 10 min); needs one solar spectrum file (see below) |
| The scene, geometry, longwave and heating chain | `records/reference/` | rerun by `python reproduce.py --tier full` after the external data are in place (CERES, surface reflectivity, AIRS, HITRAN; about a day of computing) |
| The model sweep, the runs of the model group's radiation code, the MODTRAN comparisons, the AIRS and EPIC reductions | `records/shipped/` | not regenerated: the derived records are shipped |

`data/PROVENANCE.md` lists every input: what is shipped, what must be downloaded and from where, and which
records are shipped because their inputs are not public. Its Sect. 4 lists what an external reader cannot
obtain from this repository (the model sweep and the model cloud fields, the radiation code of the model group,
the MODTRAN files, the solar spectrum, Part 1), why, the lawful route to each, and what is shipped in its place.

MODTRAN is licensed software. This repository contains no MODTRAN code, input deck, data file or raw output,
only our derived records of the comparisons (`records/shipped/outputs/paper2/modtran_*.json`,
`fig3_*.json`, `lederer_fig3.json`) and one transmittance table computed with it
(`CSVFiles/gas_transmittance_modtran6.npz`). The solar spectrum of the paper is a file of the MODTRAN
distribution and is not shipped (`data/PROVENANCE.md`). The model output and the code of the model group are
not shipped either.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or later. Run everything from the repository root.

## Reproduce

```bash
python reproduce.py                  # joins, budget, tables, figures from the records (seconds)
python reproduce.py --tier particle  # + particle factors and channel conditioning (about 10 min)
python reproduce.py --tier full      # + scene, geometry, longwave, heating (external data, about a day)
python reproduce.py --list           # the steps of each tier and what they write
pytest -q                            # the manuscript tables against the records
```

The driver copies `records/shipped/` and `records/reference/` into `outputs/`, reruns the steps of the tier,
and compares the records under `outputs/` with `records/reference/` (`tools/compare_records.py`, relative
tolerance 1e-6). It then checks that the numbers of the manuscript tables (Tables 1--4 and the product-uncertainty table) (`manuscript_tables/`) follow
from the records (`scripts/paper2_tables.py`). Logs go to `logs/`, figures to `figures/`; the figures of the
paper are in `records/reference/figures/` for comparison.

### What the comparison tests

The comparison covers every reference record, but only part of them is regenerated in a given tier. Each
compared record is therefore labelled, and the summary prints three counts:

| Label | Meaning | What agreement shows |
|---|---|---|
| `fresh` | calculated in this run from the input data | the calculation is reproduced |
| `cached` | recomputed in this run from stored records or cached points (the joins, the budget, the tables, the master curves from `srf_master_full_points.json`) | the join is reproduced, not the calculation behind its inputs |
| `seeded` | not touched by any step of the tier: the file is the reference copy | nothing; agreement is trivial |

Only the `fresh` count is a regeneration test. The table check likewise joins fresh, cached and seeded records in
the lower tiers. `python reproduce.py --list` marks the steps of the second kind with `JOIN:`, and
`logs/record_kinds.json` holds the label of every record.

### Inputs required by each tier

| Tier | Inputs outside the repository | Complete command |
|---|---|---|
| `joins` | none | `python reproduce.py` |
| `particle` | one file: the solar spectrum `external_data/solar/modtran6_sun05med2_irradiance.dat` (from a MODTRAN 6 installation, `data/PROVENANCE.md`) | `mkdir -p external_data/solar && cp <MODTRAN 6 installation>/DATA/SUN05med2irradwnNormt.dat external_data/solar/modtran6_sun05med2_irradiance.dat && python reproduce.py --tier particle` |
| `full` | the solar spectrum; `external_data/CERES/` (CERES EBAF-TOA Ed4.2.1 subset); `external_data/SurfaceLER/` (built by `scripts/paper2_surface_ler_climatology.py` from the two KNMI/TEMIS files); `external_data/AIRS/` (AIRSIL3MSOLR v6.1); the HITRAN2020 line lists (`python fetch/fetch_hitran.py`); exact file names and sources in `data/PROVENANCE.md` | `python fetch/fetch_hitran.py && python reproduce.py --tier full` |

The `particle` tier needs no scene data. Its master-curve step reads the per-population conversions from the
shipped cache `srf_master_full_points.json` and loads the CERES and surface-reflectivity files only if a
population is missing from that cache (it then needs the inputs of tier `full`). In the `particle` tier the
particle record and the conditioning record are `fresh`; the master-curve record is `cached`.

## Layout

| Path | Contents |
|---|---|
| `scripts/` | the analysis scripts of the paper; `paper2_config.py` holds the configuration (anchor channel 448 nm, color ratio 448/1544 nm, optics conventions of Part 1) |
| `sage3/` | the forward-model package shared with Part 1 (Mie optics, materials, atmosphere, trace gases) |
| `CSVFiles/`, `external/`, `GloSSAC/` | shipped input data (optical constants, digitized curves, gas tables, the GloSSAC subset) |
| `records/shipped/` | records of the steps that are not regenerated here |
| `records/reference/` | records, generated tables and figures of the paper for every other step |
| `manuscript_tables/` | the six tables of the manuscript, review markers and comments stripped |
| `reproduce.py`, `tools/compare_records.py` | the driver and the record comparison |
| `data/PROVENANCE.md` | sources and licenses of all data |
| `external_data/` | external data placed by the user (not tracked) |

The directory names of the inputs are those of the working repository of the paper, so that the scripts run
unchanged.

## Script behind each result

| Result | Script | Record |
|---|---|---|
| Particle factor, color ratio, master curve, sulfate partition (with the particle-factor and master-fit tables) | `paper2_block_a_calibrated.py`, `paper2_srf_master_full.py`, `paper2_master_curves_figure.py` | `block_a_calibrated.json`, `srf_master_full.json` |
| One ratio against three channels | `analyze_multiband_conditioning.py` | `multiband_conditioning.json` |
| Spectral scene and geometry | `analyze_spectral_scene_correction.py`, `analyze_srf_geometry.py`, `analyze_srf_maps.py`, `paper2_cloud_state_average.py`, `paper2_cloud_tau_stats.py`, `paper2_gas_product_test.py`, `paper2_above_layer_rayleigh.py`, `paper2_above_layer_decomposition.py`, `paper2_geometry_audit.py`, `paper2_scene_verification.py`, `paper2_epic_band_test.py` | `spectral_scene*.json`, `srf_geometry.json`, `srf_maps.json`, and the records named after the scripts |
| Longwave factor | `analyze_srf_lw.py`, `analyze_lw_above_layer.py`, `paper2_airs_lw_scene.py`, `derive_diffusivity.py` | `srf_lw.json`, `lw_above_layer.json`, `airs_lw_scene.json`, `diffusivity.json` |
| Validation against MODTRAN | `paper2_modtran_fixed_angle.py`, `paper2_modtran_cloudy_compare.py`, `paper2_modtran_latitude_cloudy.py`, `paper2_fig3_decomposition.py`, `paper2_fig3_spectral_bands.py`, `reproduce_lederer_fig3.py`, `paper2_column_adding.py` and the figure scripts | `modtran_*.json`, `fig3_*.json`, `lederer_fig3.json`, `rrtmg_column_*.json` |
| Validation against the model sweep (with the validation table) | `validate_srf_model.py`, `validate_srf_model_seasons.py`, `paper2_model_scenario_compare.py`, `paper2_model_cases_compare.py`, `paper2_sweep_lw_steps.py`; preparation of the sweep data `paper2_sweep_*.py`, `paper2_adopt_model_records.py` | `validate_srf_model_*_rerun2611_az.json` (the sweep of the paper), `model_*.json`, `sweep_lw_steps_rerun2611_az.json` |
| Numbers the text derives from stored arrays or from two stored values | `paper2_derived_numbers.py` | `derived_numbers.json` |
| Heating | `analyze_q_profile.py`, `analyze_q_maps.py`, `validate_q_lbl.py`, `validate_q_pinatubo.py`, `validate_q_rrtmg.py` | `q_profile.json`, `q_maps.json`, `validate_q_*.json` |
| Error budget (with the budget table) | `paper2_error_budget.py` | `error_budget.json` |
| Part-1 numbers quoted in the paper | `paper2_part1_numbers.py`, `paper2_optics_consistency.py` | `part1_numbers.json`, `optics_consistency.json` |
| Uncertainty of the delivered product (joint retrieval-to-product experiment, classified budget, partition amplitude, sampling) | `paper2_product_uncertainty.py`, `paper2_product_uncertainty_table.py` | `product_uncertainty.json`, `tables/product_uncertainty.tex` |
| Uncertainty of the product in local monthly cells (twelve 10-degree bands between 60S and 60N, four months; the table of the paper) | `paper2_product_uncertainty_local.py`, `paper2_product_uncertainty_table.py` | `product_uncertainty_local.json`; cache of the exact local conversions `product_uncertainty_local_points.npz` (rebuilt by `--points` in tier `full`) |
| Share of the operational forcing carried by thick cloud | `paper2_cloud_depth_share.py` | `cloud_depth_share.json` (tier `full`) |
| Effect of the layer-column quadrature correction on the line-by-line results | `paper2_lbl_column_fix_effect.py` | `lbl_column_fix_effect.json` (tier `full`, HITRAN) |
| Closure of the albedo unmixing and of the finite-optical-depth factors on the exact spectral column | `paper2_unmix_closure.py` | `unmix_closure.json` (shipped: the water columns come from the model's reference state) |
| The unmixing of the product (the layer imprint from the chain itself, iterated on the measured albedo pair) and its test on the operational zonal monthly scenes | `paper2_layer_imprint.py`, `paper2_unmix_closure_scenes.py` | `unmix_closure_scenes.json` (shipped: needs the CERES and surface-reflectivity files; not rerun here) |
| Local longwave adjustment against a line-by-line full-column adjustment | `paper2_lw_fdh_column.py` | `lw_fdh_column.json` (tier `full`, HITRAN) |
| The adopted longwave factor: the full-column adjustment on the observed scene by latitude (instantaneous effect at the top minus the escape share times the layer heating) | `paper2_lw_full_column.py`, `paper2_lw_adopted.py` | `lw_full_column.json` (tier `full`) |
| Temperature of the layer from a reanalysis climatology | `paper2_layer_temperature.py`, `fetch/fetch_layer_temperature.py` | `layer_temperature.json` (tier `full`) |
| Time scale of the stratospheric temperature adjustment | `paper2_adjustment_time.py` | `adjustment_time.json` (tier `full`, HITRAN) |
| Heating form against the exact line-by-line heating on cloudy columns | `paper2_cloudy_lbl.py` | `cloudy_lbl.json` (tier `full`, HITRAN) |
| Term-by-term longwave budget of the layer on the observed scene (particle heating, column heating, effects at the top and below the layer) | `paper2_heating_terms.py` | `heating_terms.json` (tier `full`) |
| Change of the solar heating of the stratosphere by the scattering layer | `paper2_solar_heating.py` | `solar_heating.json` (shipped: read from the MODTRAN columns) |
| Independent discrete-ordinate check of the instantaneous longwave terms | none here | `disort_compare.json` (shipped: the ratios the paper uses; the runs are a coauthor's and are not part of this repository) |
| Spectral and temperature sensitivity of the heating observable | `paper2_heating_scene_uncertainty.py` | `heating_scene_uncertainty.json` (shipped: AIRS yearly spectra) |
| Held-out test of the expected model forcing | `paper2_expected_model_heldout.py` | `expected_model_components.json` (shipped: needs the sweep fields), `expected_model_heldout.json` (join) |
| Kernel against the exact column for calcite, dolomite and alumina | `paper2_modtran_latitude_cloudy.py --material` | `modtran_latitude_cloudy_o3b_rab_o3m_b0.1_<material>.json` (shipped: on the MODTRAN columns) |
| Tested domain of the conversion with the largest local departures | `paper2_validation_domain.py` | `validation_domain.json`, `tables/validation_domain.tex` |
| Pinatubo: what the calculation ingests and the range of the export fraction | `paper2_pinatubo_export_range.py` | `pinatubo_export_range.json` |
| Pinatubo: the calculated heating against observed tropical temperature series (two reanalyses, the microwave lower-stratosphere channel; the QBO regressed out) | `paper2_pinatubo_temperature_series.py`, `fetch/fetch_pinatubo_temperature.py` | `pinatubo_heating_series.json`, `pinatubo_temperature_test.json` (tier `full`, after the fetch), Fig. `pinatubo_temperature_series` |
| Temperature scale of the heating under the damping times fitted to Pinatubo, and the averaging time against the tropical variability | `paper2_heating_temperature_scale.py` | `heating_temperature_scale.json` (join) |
| The six tables | `paper2_tables.py` (Tables 1--4), `paper2_product_uncertainty_table.py`, `paper2_validation_domain.py` | `outputs/paper2/tables/*.tex` |

## The model sweep and the model group's radiation code

The model comparison of the paper uses the radiation code of the model group after their corrections of
November 2026 (the direct beam below the aerosol layer in the modified shortwave scheme, the radius lookup, the
refined optical tables and the seasonal coefficient dates; their versions 0.5.1 of the RRTMG fork, 0.2.1 of
the extension and of the inputs, 0.2.2 of the climate package), and their rerun of the 452-case sweep with
that code.

- `scripts/paper2_config.py` names the sweep of the paper, `SWEEP_TAG = "_rerun2611_az"`: the rerun sweep, with
  the forcing of a zero-aerosol run of the same protocol subtracted from the model forcing of each case (the
  matched zero-aerosol control). The control differs from the reference state by about -0.12 to -0.13 W m-2 in
  the global all-sky shortwave, which is not aerosol forcing; every sweep ratio of the paper is against the
  matched control (`derived_numbers.json`, block `sweep/target`, holds the offset and the medians against both
  targets). The tables, the derived numbers, the error budget and the two joins with the runs of the model
  group's code read the records with this tag.
- The other sets are shipped for comparison: `_rerun2611` (the rerun sweep, model forcing as stored, perturbed
  minus reference), `_az` (the earlier sweep of July 2026 with the same zero-aerosol subtraction) and the
  untagged records (the earlier sweep as stored). `validate_srf_model.py` selects them with the environment
  variables `SWEEP_SET` and `SWEEP_TARGET`.
- The records `model_scenario_test.json`, `model_scenario_fixed_mu0.json`, `model_fig3_test.json` and
  `model_cases/` are runs of the corrected code; each carries a `code_versions` block. The `_beamonly` records
  are the earlier code with only the direct-beam correction. The scenario, fixed-angle and 28-case runs use
  the aerosol fields of the rerun sweep; the corrected code reproduces the stored shortwave forcing of the
  sweep to 0.1 % in the median of the 28 cases against the matched control (0.965 against the forcing as
  stored). The runs of the corrected code on the fields of the earlier sweep are kept with the suffix
  `_julyfields`.
- The joins `model_scenario_compare.json` and `model_cases_compare.json` (`paper2_model_scenario_compare.py`,
  `paper2_model_cases_compare.py`) read the stored forcing from the model group's own files, so they are
  shipped records here and are not part of `reproduce.py`.
- The closure records of earlier states of the conversion (`validate_srf_model_spectral_cloudlift_*`,
  `_layermumean_*`, `_eq3_*`, `_gas_*`, `_swbands_*`) are kept as stored and are not regenerated by the present
  code.

None of these records can be regenerated here: the sweep data and the code belong to the model group. The
scripts `paper2_sweep_fetch_rerun2611.py`, `paper2_sweep_build_rerun_aggregate.py` and
`paper2_sweep_build_july_az.py` document how the sweep data were fetched (from a list of sources that is not
shipped) and brought to the format that `validate_srf_model.py` reads. The drivers that call the model group's
code and the installation scripts of that code are not included.

## Status of the regeneration test

Round 73 of the paper (2 to 3 January 2027, the revision after the seventh internal referee report).

**Monitoring-target study, state-resolved.** `monitoring_target_coag.json` now holds, per burden row, the statistics of the
single particle states (`zonal_band.<row>.state_resolved`): the number of band-months with a state above 10 % of the
nominal forcing, the pooled error with each state divided by its own forcing, the absolute errors, and the range of the
forcing of the states at the optical depth and at the mass of the row. `monitoring_target_coag_p1v1.json` is the same run
with only the four single-sounding thresholds of the first preprint of Part 1 (`--part1 v1`).

**Per-box records.** `records/reference/outputs/paper2/monitoring_target_scene.npz` holds the scene of the 1000-km boxes and
`monitoring_target_coag_boxes.npz` the errors per box. Arrays are indexed (month, band, box) with the months January, April,
July, October, the twelve 10-degree bands from 60S to 60N, and up to 40 boxes per band (`n_box` gives the number per band;
entries beyond it are NaN). In the scene file: `R_box` the box-to-band ratio of the shortwave conversion, `A_box` and
`sigA_box` the albedo and its interannual spread, `sol_box` the insolation, `olr_box` the outgoing longwave, `KUP_box` the
longwave kernel, `sigI_box` the interannual spread of the longwave term. In the error file the keys are
`<material>|<row>|<case>|rms_total` and `std_total` in per cent of the nominal instantaneous forcing of the box,
`<material>|<row>|bias` and `std`, and `<material>|den_per_tau` the denominator. A box-month is rated when its band-month
has a sounding (`soundings.per_band_month_four_months` in the JSON record). Regeneration, with the AIRS and CERES data in place:
`python scripts/paper2_monitoring_target_scene.py`, then `python scripts/paper2_monitoring_target.py --material <m> --prior
coagulation` for the four materials, then `python scripts/paper2_monitoring_target.py --merge --prior coagulation`.
The box records are seeded copies and are not steps of the driver.

**The humidity input of the shortwave scene is shipped (round 74).** The seasonal zonal-mean water vapor of the shortwave
scene is that of the four seasonal reference states of the two-dimensional model, an ERA5-based climatology.
`CSVFiles/h2o_seasonal_reference_states.npz` holds the only fields that are read: the latitude grid (90), the pressure
bounds (51, hPa) and the specific humidity (kg/kg) per season. `gas_absorption.H2OClimatology` reads it, and
`tests/test_h2o_climatology.py` checks the water columns against the values obtained from the original model files. The
scene steps of the full tier were not rerun here with it; the reader returns identical columns.

**The discrete-ordinate runs are shipped (round 74).** `data/disort/` holds the set-up of the runs (`README.txt`: solver,
streams, spectral range, columns, layer, cloud sub-columns and the seven cloud cases, definitions) and their results per
latitude band and per latitude with the no-aerosol fluxes, the window parts and the layer temperatures. They are a
coauthor's calculations with libRadtran. `scripts/paper2_disort_compare.py` is now a step of the default tier and
regenerates `disort_compare.json` in full.

**Fig. 4.** `records/reference/figures/srf_lw.png` is the figure of the manuscript.

Round 72 of the paper (2 January 2027). `scripts/paper2_offfamily_states.py` estimates the error of the conversion when the
particles leave the coagulation family by a sulfuric-acid shell or by the loss of the largest particles below the
tropopause (`offfamily_states.json`). It needs the AIRS spectrum and is not a step of the driver; its record is a seeded
copy of the working repository.

Round 71 of the paper (2 January 2027). The monitoring-target study adopts one assumption on the particle states: every
material lies on its coagulation family (36 states; reference family limited to the radii of the sequence and widths
1.31 to 1.60). `scripts/paper2_monitoring_target.py --prior coagulation` writes `monitoring_target_coag.json`, which is now
the source of the monitoring-target table. `monitoring_target.json` is the case without the assumption.
`scripts/paper2_product_uncertainty_local.py --prior coagulation` writes `product_uncertainty_local_coag.json`; the
product-uncertainty table is unchanged and uses the wide set of states. Both new records are seeded copies of the working
repository, as the other records of this study.

Rounds 69 and 70 of the paper (1 to 2 January 2027, the revision after the sixth internal referee report).

**The Part-1 record is pinned.** `scripts/paper2_part1_record.py` reads the bundled adopted record
(`records/shipped/outputs/paper1/restored_results_adopted_part1.json`) and checks its SHA-256. A sibling checkout of the
Part-1 repository is no longer read. Another file is used only through the environment variable `PART1_ADOPTED`.

**The full tier rebuilds the full-column longwave factor before its consumers.** The longwave and geometry steps run
first with `LW_FORM=local`, then the line-by-line check and `paper2_lw_full_column.py`, then the two steps again with the
adopted factor. In the working repository of the paper this sequence was run with `lw_full_column.json` deleted first.
It rebuilt `lw_full_column.json`, `srf_geometry.json`, `srf_lw.json` and `lw_above_layer.json` identically.
`lw_fdh_column.json` changed by 7e-5 in three diagnostic keys of the local form and is the refreshed copy here.

**Table D1 uses the explicit spectral monthly longwave factor** (`paper2_product_uncertainty_local.py`, default
`--lw-form spectral`; the terms are `ref6_lw_monthly_terms.npz`, built by `paper2_ref6_lw_monthly.py --terms` in tier
`full`). The earlier record is `product_uncertainty_local_proxy.json`.

**New records.** The checks made for the referee report (`scripts/paper2_ref6_*.py`, `ref6_*.json`), the study of the
monitoring target (`paper2_monitoring_target*.py`, `monitoring_target.json`, `manuscript_tables/monitoring_target.tex`),
and the paired comparison of the comparison branch and the product branch on the sweep fields
(`paper2_model_paired_scenes.py`; its record is shipped, because the sweep fields are not public). The script and record
of the heating budget that hold values of the discrete-ordinate runs are not shipped. The per-material parts and caches
of the monitoring-target study are not shipped; its scripts rebuild them from the scene data in about an hour.

**Tested in an isolated copy, with no Part-1 repository beside it.** Tier `joins`: 88 of 88 records agree (1 fresh,
17 cached, 70 seeded). Tier `particle`: 88 of 88 agree (5 fresh, 20 cached, 63 seeded), including the regenerated
`product_uncertainty_local.json`. The manuscript-table test passes. Tier `full` was not rerun as a whole; the new
`ref6_*`, `monitoring_target*` and `model_paired_scenes` records have no step in the driver except the two table steps
and are seeded copies of the working repository.

Rounds 59 to 68 of the paper (31 December 2026 to 1 January 2027).

**The sulfate background is that of Part 1's current text.** One sulfate mode (median radius 60 nm, width 1.8;
80 nm and 1.8 after Hunga Tonga) carries the 525-nm extinction. Part 1's gray term (5 % and 4 % of that extinction)
carries no forcing here and is not counted. `BACKGROUND=twocomp` in `paper2_block_a_calibrated.py` restores the
two-mode backgrounds used before. The particle record, the master curve, the partition, the error budget, the
product uncertainty and their tables were rerun in the working repository of the paper and are replaced here.

**The longwave factor of the product is the full-column adjustment on the observed scene.** The local form
(secant 1.66, return of the layer heating by the aerosol alone) remains the form of the comparison with the model
sweep. The net forcing per teragram moved from -0.140 to -0.134 W m^-2 for silica, and to -0.215, -0.221 and
-0.154 for calcite, dolomite and alumina. `LW_FORM=local` in `paper2_lw_adopted.py` restores the local form.

**The temperature of the layer is a reanalysis climatology** (`layer_temperature.json`) in place of a nine-point
table; `T_LAYER=table` restores the table.

New records: `lw_full_column.json`, `layer_temperature.json`, `adjustment_time.json`, `cloudy_lbl.json`,
`heating_terms.json`, `solar_heating.json`, `disort_compare.json`, `heating_temperature_scale.json`.

What was tested here for this update: tiers `joins` and `particle` (all 64 compared records agree at a relative
tolerance of 1e-6, 8 of them calculated from the input data), the manuscript-table test, and a rerun of
`paper2_layer_temperature.py`, `paper2_lw_full_column.py` and `paper2_heating_terms.py`, which reproduce their records. Tier `full` was not rerun here; its records are those of the
working repository. `part1_numbers.json` is the join of this repository on its shipped Part-1 density table.


Round 51 of the paper (2 to 3 December 2026, the revision after the second internal referee report).

**A quadrature error in the line-by-line gas columns was corrected.** In three scripts the column of a gas in a
layer was integrated with the trapezoid rule over the whole altitude grid after masking the profile to the layer
with both end points, so neighboring layers counted their shared boundary twice. The excess was 8 to 11 % of the
column in `paper2_lw_fdh_column.py`, 11 to 14 % in `validate_q_lbl.py`, and 1 to 2 % above 20 km in
`analyze_lw_above_layer.py`. Each gas is now integrated on the layer's own interval, with the profile interpolated
to the edges and the representative temperature and pressure taken from the same interval. This is the default;
`COLUMN_QUADRATURE=overlap` reproduces the earlier construction in `validate_q_lbl.py` and
`analyze_lw_above_layer.py`. Every dependent record was rerun in the working repository of the paper and is
replaced here. Effect: the ratios of the full-column longwave test moved by at most 0.004; the silica longwave
factor moved from 7.560 to 7.555 per unit optical depth and the net forcing per teragram from -0.14042 to
-0.14046; the single-column heating values of the line-by-line validation moved by 2 to 5 %.
`lw_fdh_column.json` now stores the column conservation and the angular and vertical convergence of the test, and
`lbl_column_fix_effect.json` the before and after.

Also new: the joint uncertainty experiment in local monthly cells (`product_uncertainty_local.json`, the
product-uncertainty table of the paper), the share of the forcing on thick cloud (`cloud_depth_share.json`), the
exact monthly mean in the Pinatubo response (`pinatubo_temperature_test.json`), and the tested-domain table in
three floats with the kind of every local value.

| Tier | Compared | Fresh | Cached | Seeded | Differ |
|---|---|---|---|---|---|
| `joins` | 58 | 1 | 15 | 42 | 0 |
| `particle` | 58 | 5 | 18 | 35 | see below |

The `particle` tier was run in this directory with existing phase-table caches. Its fresh records are the particle
record and its master-curve table, the conditioning record, the diffusivity record and the product-uncertainty
record; the local-cell experiment (about 19 min) is recomputed from the cached local conversions and reads no
scene data beyond the shipped AIRS reduction. In that run six files differed from the copies taken from the
working repository: `block_a_calibrated.json`, `error_budget.json` and its generated table, `product_uncertainty.json`,
`product_uncertainty_local.json` and the product-uncertainty table. The cause is that these four steps had not been
rerun in the working repository after the corrected longwave factor changed the net forcing per teragram in its
fourth digit. The regenerated files are adopted as the reference here (relative changes of 3e-4 in the deployment
burdens and at the per-mille level in the uncertainty records; three cells of the product-uncertainty table move by
one in the last digit). The `joins` tier was rerun after the adoption and agrees throughout; the `particle` tier was
not rerun after it. The manuscript copies of Tables 1--4 and of the product-uncertainty table pass their checks.

Two joins were found stale in the working repository and are regenerated here: `expected_model_heldout.json`
(its net ratios follow the rerun longwave of the sweep, changes of at most 0.3 %) and `validate_q_rrtmg.json`
(it reads the line-by-line calibration factor of the corrected column, 0.916 to 0.913). The reference copies in
this repository are the regenerated ones.

Not rerun from this repository in this round: tier `full`. The records of the corrected line-by-line scripts,
of the scene chain, of `cloud_depth_share.json`, `lbl_column_fix_effect.json`, the two Pinatubo temperature
records and the cache `product_uncertainty_local_points.npz` are the copies from the working repository.

Earlier rounds:

Round 48 of the paper, second snapshot (1 December 2026, the revision after the internal referee report): eight
scripts and their records were added (product uncertainty, unmixing closure, full-column longwave test, heating
sensitivity, held-out expected model, other-material kernel test, tested-domain table, Pinatubo range). Both lower
tiers were run in a clean copy of the tracked files with the solar spectrum as the only external file.

| Tier | Compared | Fresh | Cached | Seeded | Differ |
|---|---|---|---|---|---|
| `joins` | 53 | 1 | 15 | 37 | 0 |
| `particle` | 53 | 5 | 17 | 31 | 0 |

In the `particle` tier the fresh records are the particle record and its master-curve table, the conditioning
record, the diffusivity record and the product-uncertainty record (the joint experiment, about 18 min). The
held-out record, the tested-domain record and table, the Pinatubo range and the product-uncertainty table are
joins of shipped or reference records. The manuscript copies of Tables 1--4 and of the product-uncertainty table
pass their checks; the tested-domain table is generated and has no separate check. `lw_fdh_column.json` belongs
to tier `full` (HITRAN line data) and was not rerun here. `unmix_closure.json`, `heating_scene_uncertainty.json`,
`expected_model_components.json` and the three other-material kernel records are shipped and cannot be
regenerated from this repository (see `data/PROVENANCE.md`, Sect. 3).

Round 49 adds the unmixing of the product as a code path (`scripts/paper2_layer_imprint.py`; the optional `tau_layer`
argument of `srf_month` leaves the climatological product unchanged), its test on the operational scenes
(`unmix_closure_scenes.json`, shipped), and the comparison of the Pinatubo heating with observed temperature series.
The temperature and wind files are public but are not redistributed here; `fetch/fetch_pinatubo_temperature.py`
downloads them (46 MB) into `external_data/pinatubo_temperature/`, and the two Pinatubo steps then run in tier `full`.
They were not rerun from this repository; their records are reference copies. `unmix_closure.json` is the rerun on
the shared iteration and agrees with the earlier record to 0.1 %.

First snapshot of round 48:

Round 48 of the paper (1 December 2026, after the internal referee report): the `particle` tier was run in a clean
copy of the tracked files with the solar spectrum as the only external file (no CERES, surface-reflectivity, AIRS
or HITRAN data present). All steps ran (about 12 min, from empty phase-table caches). Of the 46 compared records,
4 are `fresh` (the particle record and its master-curve table, the conditioning record, the diffusivity record),
12 are `cached` (the master-curve record from the cached points, the joins, the budget and the four generated
tables) and 30 are `seeded`; none differs. Before this round the master-curve step loaded the CERES file even
when every point was cached, so the tier failed without the scene data.

Earlier state, kept for the record:

State of this snapshot (1 December 2026, round 43 of the paper), tested on macOS with Python 3.14, numpy 2.5, scipy 1.18,
miepython 3.3:

- `python reproduce.py` (no external data): all steps run; the 46 compared records and generated tables agree
  with the reference to the tolerance; the four manuscript tables pass.
- `python reproduce.py --tier particle` (with the solar spectrum file in place and the phase-table caches of an
  earlier run present; about 3 min): the particle record, the master-curve record and the multi-channel
  conditioning record are regenerated and agree with the reference, including the sulfate partition block.
- Steps of tier `full` tested one at a time with the external data in place, from empty caches, on the snapshot of 30 November (not repeated on this one): the heating
  profile, the heating map, the Pinatubo test (on the shipped GloSSAC subset), the geometry audit and the
  column-test figure regenerate their records to the tolerance.
- Not rerun in this repository: the remaining steps of tier `full` (spectral scene 50 min, geometry 20 min,
  gas product test 15 min, line-by-line validation, cloud statistics, per-cell maps 7 h, master curve 13 h on
  one core). They ran in the working repository of the paper with the same scripts; their records are the
  reference copies. `fetch/fetch_hitran.py` has not been exercised here.
- The scripts that drive MODTRAN and the model group's code are included where they are ours
  (`paper2_modtran_*.py`, `paper2_rrtmg_column_test.py`); they need the licensed software or the model data and
  were not run here. The three drivers of the model group's own radiation code are not included.

## License

Code: MIT (`LICENSE`). Derived data and figures: CC BY 4.0 (`data/LICENSE`); third-party sources keep their
own terms (`data/PROVENANCE.md`).
