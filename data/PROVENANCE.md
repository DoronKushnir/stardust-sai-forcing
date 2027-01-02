# Data provenance

Input data keep the directory names of the working repository of the paper (`CSVFiles/`, `external/`,
`GloSSAC/`), so that the scripts run unchanged. Three classes of data are distinguished.

## 1. Shipped inputs (small, redistributable)

| Path | Contents | Source |
|---|---|---|
| `CSVFiles/SiO2_*.yml`, `Popova.yml`, `Al2O3_Querry-*.yml`, `Dolomite_Querry-*.yml` | optical constants of silica, alumina and dolomite | refractiveindex.info (CC0) and the cited papers, as in the Part-1 repository |
| `CSVFiles/{calcite,dolomite,alumina}_optical_*Ray.csv` | ordinary and extraordinary ray tables of the three uniaxial crystals | the cited papers, as in the Part-1 repository |
| `CSVFiles/palmer_williams_75_*.csv` | Palmer and Williams (1975) 75 wt % H2SO4 optical constants | digitized tables, as in the Part-1 repository |
| `external/hitran_ri/hitran_ri/ascii/myhre_h2so4/` | Lund Myhre et al. (2003) H2SO4/H2O optical constants (two members) | HITRAN aerosol refractive-index collection |
| `CSVFiles/Lederer2026_*.csv`, `Segev2026_Fig2b.csv` | digitized curves of Lederer et al. (2026) Figs. 2, 3, B2a and Segev et al. (2026) Fig. 2b | the cited papers |
| `CSVFiles/trace_gases/{afgl,mpi_mainz,mt_ckd}/` | AFGL standard profiles, MPI-Mainz ozone cross sections, MT_CKD water continuum | the cited public tables, as in the Part-1 repository |
| `CSVFiles/gas_transmittance_modtran6.npz` | slant-path transmittances of water vapor (as a function of column and airmass) and of the uniformly mixed gases (O2, CO2, CH4, N2O) between 0.25 and 4 µm | computed by us with MODTRAN 6.0.3 on a tropical reference column; a derived table, no MODTRAN code or data file |
| `GloSSAC/GloSSAC_V2.23_subset.nc` | GloSSAC V2.23 restricted to 525 and 1020 nm below 40 km | NASA GloSSAC V2.23 (Thomason et al., 2018); the subset of the Part-1 repository |

## 2. External data, not shipped (place under `external_data/`)

| Path under `external_data/` | What | Where to obtain it | Needed by |
|---|---|---|---|
| `solar/modtran6_sun05med2_irradiance.dat` | solar irradiance spectrum, 1361 W m-2 (file `SUN05med2irradwnNormt.dat` of the MODTRAN 6 distribution, two header lines, wavenumber and irradiance columns) | a MODTRAN 6 installation (licensed). The environment variable `SAGE_SOLAR_SPECTRUM=planck` replaces it by a 6000-K Planck function; the numbers then differ from the paper | tiers `particle` and `full` |
| `CERES/CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202507b.nc` | CERES EBAF-TOA Ed4.2.1 monthly 1-degree fields, March 2000 to July 2025: `toa_sw_all_mon`, `toa_sw_clr_c_mon`, `toa_lw_all_mon`, `toa_lw_clr_c_mon`, `solar_mon`, `cldarea_total_daynight_mon`, `cldpress_total_daynight_mon`, `cldtau_total_day_mon` (830 MB) | https://ceres.larc.nasa.gov/data/ (subsetting tool, Earthdata login) | tier `full` |
| `SurfaceLER/surface_LER_1deg_climatology.nc` | spectral surface reflectivity climatology on the CERES grid (128 MB), built by `scripts/paper2_surface_ler_climatology.py` from the two files below | built locally | tier `full` |
| `TEMIS/GOME-2_MetOp-ABC_MSC_025x025_surface_LER_v4.1.nc`, `TEMIS/TROPOMI_Sentinel-5P_0125x0125_surface_DLER_v2.3.nc` | KNMI/TEMIS surface LER databases (2.3 GB and 15 GB) | https://www.temis.nl/surface/albedo/ (no login) | building the LER climatology |
| `AIRS/` | AIRS level-3 monthly spectral OLR, AIRSIL3MSOLR v6.1, 240 files 2003-2022 (7.5 GB); `scripts/paper2_airs_lw_scene.py` reduces them to `airs_specolr_climatology_2003-2022.nc` and to the zonal record | NASA GES DISC (Earthdata login) | the per-cell heating map; the zonal record `airs_lw_scene.*` is shipped |
| `EPIC/` | DSCOVR/EPIC L1B v4 images, L2 cloud v03 and L2 total ozone v03 for the days listed in `scripts/paper2_epic_band_test.py` | NASA ASDC (Earthdata login) | `scripts/paper2_epic_band_test.py`; its record is shipped |
| `pinatubo_temperature/` | NCEP/NCAR Reanalysis 1 and NCEP-DOE Reanalysis 2 monthly air temperature on pressure levels, 20S-20N, 1979-1999, and Reanalysis 1 zonal wind, 5S-5N (NOAA PSL; Kalnay et al., 1996; Kanamitsu et al., 2002); the FU Berlin equatorial zonal-wind series `qbo.dat` (Naujokat, 1986); the MSU/AMSU lower-stratosphere channel, tropical monthly anomalies, RSS v4.0 (Mears and Wentz, 2009) and UAH v6.0 (Spencer et al., 2017); 46 MB, accessed 2026-12-01 | `python fetch/fetch_pinatubo_temperature.py` (public, no account); not redistributed here | `scripts/paper2_pinatubo_temperature_series.py` (tier `full`); its records are shipped as reference copies |
| `layer_temperature/iri_cdas1_temp_clim_1991_2020.nc` | NCEP/NCAR Reanalysis 1 (CDAS-1) monthly temperature on pressure levels, January 1991 to December 2020, 100 to 20 hPa, zonal mean, monthly climatology (Kalnay et al., 1996) | IRI/LDEO Climate Data Library (no login); `python fetch/fetch_layer_temperature.py` | `scripts/paper2_layer_temperature.py` (tier `full`); its record `layer_temperature.json` is in `records/reference/` |

The line-by-line longwave steps (`scripts/analyze_lw_above_layer.py`, `scripts/validate_q_lbl.py`) read HITRAN2020 line
lists in HAPI format from `CSVFiles/trace_gases/hitran_cache/`: the tables `o3_w0`, `co2_w0`, `co2_w1`, `h2o_w0`,
`ch4_w0`, `n2o_w0`, `n2o_w1` (`.data` and `.header`), fetched with HAPI (`hitran-api`, https://hitran.org) over the
wavenumber windows set in `sage3/trace_gases.py` by `python fetch/fetch_hitran.py` (28 MB). They are not shipped.

## 3. Not public: records shipped instead (`records/shipped/`)

| Records | Produced from | Why not regenerated here |
|---|---|---|
| `validate_srf_model_*.json`, `outputs/validate_srf_model/*`, `model_scenario_compare.json` | the two-dimensional model sweep of Lederer et al. (2026): aerosol fields, reference states and stored forcings | the model output belongs to the model group |
| `validate_srf_model_*_rerun2611*.json`, `*_az.json`, `outputs/validate_srf_model/*rerun2611*`, `*_az.*` | the model group's rerun of the same sweep with their corrected radiation code (November 2026), and the two sweeps with the forcing of a matched zero-aerosol run subtracted | the model output is not public; derived comparison records only |
| `model_scenario_test.json`, `model_scenario_fixed_mu0.json`, `model_fig3_test.json`, `model_cases/`, the same with the suffix `_julyfields`, the joins `model_scenario_compare*.json` and `model_cases_compare*.json`, `rrtmg_column*.json`, `rrtmg_column/` | runs of the model group's radiation code and of RRTMG on the sweep's states | the model group's code is not ours to publish |
| `modtran_*.json`, `fig3_*.json`, `lederer_fig3.json` | MODTRAN 6.0.3 runs (the model group's per-angle columns and our cloudy columns) compared with the chain | MODTRAN is licensed software; only our derived comparison records are shipped, no MODTRAN code, input deck, data file or raw output |
| `airs_lw_scene.json`, `airs_lw_scene.npz` | the AIRS reduction above | 7.5 GB download |
| `heating_scene_uncertainty.json` | the yearly zonal AIRS spectra of 2003--2022 (a cache built from the same download) | 7.5 GB download |
| `solar_heating.json` | the flux tables of our MODTRAN 6 cloudy-column runs (equatorial column, with and without the silica layer) | MODTRAN is licensed software; only the derived record is shipped |
| `disort_compare.json` | the instantaneous longwave terms of `lw_full_column.json` against a discrete-ordinate calculation by a coauthor (libRadtran/DISORT with clouds) | since round 74 the set-up and the results of the runs are in `data/disort/` and the record is regenerated by `scripts/paper2_disort_compare.py` |
| `unmix_closure.json` | exact doubling--adding columns with the water columns of the model's reference state | the reference state belongs to the model group; everything else in the script is public |
| `expected_model_components.json` | two passes of the sweep comparison on the rerun sweep fields | the sweep fields belong to the model group; `expected_model_heldout.json` is rejoined here from it |
| `modtran_latitude_cloudy_o3b_rab_o3m_b0.1_{calcite,dolomite,alumina}.json` | kernel against the exact column on the day-91 columns of the MODTRAN comparison, other materials (no MODTRAN run enters these three) | the column states come with the MODTRAN run directories |
| `epic_band_test.json`, `scene_verification.json`, `scene_verification_cells.npz` | the EPIC images and the scene verification on them | large download |
| `optics_consistency.json` | comparison of the optical constants with the Part-1 code | needs the Part-1 code tree |
| `outputs/paper1/restored_results_adopted_part1.json` | the adopted Part-1 record (thresholds of the four materials) that the paper quotes; `scripts/paper2_part1_record.py` reads it and checks its SHA-256 (`2e88c31df077b5eb9adf92a10205aec81390e1b6ab94342da2c9789199909746`). Another file is used only if the environment variable `PART1_ADOPTED` names it, and the record then says so | produced by the Part-1 repository (`stardust-sai-monitor`) |
| `outputs/paper1/restored_results_adopted_round81.json`, `outputs/particle_number_density.csv` | earlier Part-1 results, kept for the scripts that still read them | produced by the Part-1 repository |
| `model_paired_scenes.json` | the chain in the comparison branch and in the product branch on the 452 aerosol fields of the rerun sweep (`scripts/paper2_model_paired_scenes.py`) | the sweep fields belong to the model group |
| `CSVFiles/cache/rrtmg_q_result.npz` | RRTMG heating rates of the cross-check in Appendix E | run with climlab-RRTMG on a separate machine |

### Note on the line-by-line gas columns (round 51 of the paper)

Until 2 December 2026 the scripts `paper2_lw_fdh_column.py`, `validate_q_lbl.py` and `analyze_lw_above_layer.py`
integrated the column of each gas in a layer with both end points of the layer over the whole grid, which counted
the shared boundary of neighboring layers twice (column excess 8 to 14 % in the first two, 1 to 2 % in the third).
The records in this repository are from the corrected construction (non-overlapping intervals).
`lbl_column_fix_effect.json` holds the size of the change, and `COLUMN_QUADRATURE=overlap` reproduces the earlier
records of `validate_q_lbl.py` and `analyze_lw_above_layer.py`. The line-by-line spectral caches of an earlier
checkout must be deleted before a rerun; the corrected scripts write the standard cache names.

## 4. What is not public, why, and how to obtain it

An external reader cannot rerun the steps below from this repository. For each, the table gives the reason, the
lawful route to the material, and what is shipped so that the result can still be assessed.

| Material | Why it is not here | How to obtain it | What is shipped instead |
|---|---|---|---|
| Aerosol fields, reference states and stored forcings of the 452-case sweep, in its rerun of November 2026 (campaign `seasonal_sarf_campaign_20261120`, configuration `silica_d500_coag_single`: 113 injection cells in four seasons, 11 size bins) and the matched zero-aerosol control of the same protocol | output of the two-dimensional model of Lederer et al. (2026); it belongs to the model group and is not published | request to the authors of Lederer et al. (2026); the scripts `paper2_sweep_fetch_rerun2611.py`, `paper2_sweep_build_rerun_aggregate.py` and `paper2_sweep_build_july_az.py` document the file layout that `validate_srf_model.py` reads | every comparison record (`validate_srf_model_*`, `outputs/validate_srf_model/*`: per-case chain and model forcings, shortwave, longwave and clear sky, by season and injection band), for both targets and both sweeps; each record carries a `sweep_set` block (set, target, number and diameters of the size bins) |
| Cloud fields of the model's reference state (`model_cloud_dump.npz`: cloud fraction, water path and effective radius per level and latitude, dumped from the model's radiation call) | model output, as above | as above | the scene statistics derived from it in the `scene` block of each `_modelstate` record (cover, cloud pressure, optical-depth median and spread by season) |
| The radiation code of the model group (their fork of RRTMG with the modified shortwave scheme, the extension and climate packages, the optical tables) | the code belongs to the model group; its repositories are private | request to the authors of Lederer et al. (2026) | the records of our runs of that code (`model_scenario_test.json`, `model_scenario_fixed_mu0.json`, `model_fig3_test.json`, `model_cases/`, the joins), each with a `code_versions` block: RRTMG fork 0.5.1, extension 0.2.1, climate package 0.2.2, inputs 0.2.1; the run design is in the `note` and scheme blocks of each record (dates, hour angles, number of stochastic repeats) |
| MODTRAN 6.0.3 code, input decks, data files and raw output (the per-angle columns behind Fig. 3 of Lederer et al., 2026, and our overcast columns) | MODTRAN is licensed software (Spectral Sciences, Inc.); its files and raw output are not redistributable | a MODTRAN 6 license (http://modtran.spectral.com); the scripts `paper2_modtran_cloudy_request.py` and `paper2_modtran_latitude_cloudy.py build` write the input files from the configuration in the script (atmosphere, surface, cloud, layer, solar cosines), so a licensee can rerun them | the derived comparison records `modtran_*.json`, `fig3_*.json`, `lederer_fig3.json` (MODTRAN forcing and the chain's forcing per column), and the gas-transmittance table `CSVFiles/gas_transmittance_modtran6.npz` |
| Solar irradiance spectrum of the paper (`SUN05med2irradwnNormt.dat` of the MODTRAN 6 distribution; the medium-activity spectrum of Fontenla et al., 2011, normalized to 1361 W m-2) | a file of the licensed distribution | a MODTRAN 6 installation; without it `SAGE_SOLAR_SPECTRUM=planck` runs the code with a 6000-K Planck weight and different numbers | nothing; the particle and full tiers need the file |
| Part 1 of the series (Kushnir et al., in preparation) and its code | not yet public; its repository `stardust-sai-monitor` is the companion of this one | the Part-1 preprint and repository when released | the Part-1 numbers that this paper quotes, with their source keys, in `part1_numbers.json`; the Part-1 result record `outputs/paper1/restored_results_adopted_round81.json`; the check of the optical constants against the Part-1 code `optics_consistency.json` |
| AIRS, EPIC, CERES and surface-reflectivity source files | public, but large (7.5 GB, per-day images, 0.8 GB, 17 GB) | Sect. 2 above | the reductions `airs_lw_scene.*`, `epic_band_test.json`, `scene_verification*`; the CERES and reflectivity data are needed by tier `full` only |

The model output itself, the model cloud dump and the MODTRAN run directories are in no form part of this repository.

The derived data files in this repository are released under CC BY 4.0 (`data/LICENSE`); the third-party sources
keep their own terms and must be cited when the derived files are reused.
