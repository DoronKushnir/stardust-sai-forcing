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

The line-by-line longwave steps (`scripts/analyze_lw_above_layer.py`, `scripts/validate_q_lbl.py`) read HITRAN2020 line
lists in HAPI format from `CSVFiles/trace_gases/hitran_cache/`: the tables `o3_w0`, `co2_w0`, `co2_w1`, `h2o_w0`,
`ch4_w0`, `n2o_w0`, `n2o_w1` (`.data` and `.header`), fetched with HAPI (`hitran-api`, https://hitran.org) over the
wavenumber windows set in `sage3/trace_gases.py` by `python fetch/fetch_hitran.py` (28 MB). They are not shipped.

## 3. Not public: records shipped instead (`records/shipped/`)

| Records | Produced from | Why not regenerated here |
|---|---|---|
| `validate_srf_model_*.json`, `outputs/validate_srf_model/*`, `model_scenario_compare.json` | the two-dimensional model sweep of Lederer et al. (2026): aerosol fields, reference states and stored forcings | the model output belongs to the model group |
| `validate_srf_model_*_rerun2611*.json`, `*_az.json`, `outputs/validate_srf_model/*rerun2611*`, `*_az.*` | the model group's rerun of the same sweep with their corrected radiation code (November 2026), and the two sweeps with the forcing of a matched zero-aerosol run subtracted | the model output is not public; derived comparison records only |
| `model_scenario_test.json`, `model_scenario_fixed_mu0.json`, `model_fig3_test.json`, `model_cases/`, `rrtmg_column*.json`, `rrtmg_column/` | runs of the model group's radiation code and of RRTMG on the sweep's states | the model group's code is not ours to publish |
| `modtran_*.json`, `fig3_*.json`, `lederer_fig3.json` | MODTRAN 6.0.3 runs (the model group's per-angle columns and our cloudy columns) compared with the chain | MODTRAN is licensed software; only our derived comparison records are shipped, no MODTRAN code, input deck, data file or raw output |
| `airs_lw_scene.json`, `airs_lw_scene.npz` | the AIRS reduction above | 7.5 GB download |
| `epic_band_test.json`, `scene_verification.json`, `scene_verification_cells.npz` | the EPIC images and the scene verification on them | large download |
| `optics_consistency.json` | comparison of the optical constants with the Part-1 code | needs the Part-1 code tree |
| `spectral_scene_r33_planck_notop.json` | an earlier kernel variant quoted once in Appendix D | no switch reproduces it in the current code |
| `outputs/paper1/restored_results_adopted_round81.json`, `outputs/particle_number_density.csv` | Part-1 results quoted in this paper | produced by the Part-1 repository |
| `CSVFiles/cache/rrtmg_q_result.npz` | RRTMG heating rates of the cross-check in Appendix E | run with climlab-RRTMG on a separate machine |

Not shipped at all: the cloud fields of the model's reference state (`model_cloud_dump.npz`, read only by the sweep
comparison `scripts/validate_srf_model.py` with `SWEEP_CLOUD=model*`), the model output itself, and the MODTRAN run
directories.

The derived data files in this repository are released under CC BY 4.0 (`data/LICENSE`); the third-party sources
keep their own terms and must be cited when the derived files are reused.
