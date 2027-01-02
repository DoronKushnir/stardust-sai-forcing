DISORT longwave check of the Part 2 heating and forcing, 31 December 2026

Set-up
- libRadtran 2.0.6, DISORT, 16 streams, REPTRAN coarse, thermal source, 2.5 to 100 um (no flux beyond 100 um),
  surface emissivity 1. Bands saved separately; "window" is 8.0 to 12.5 um (800 to 1250 cm-1).
- Columns: 12 latitudes x 4 months (January, April, July, October), zonal monthly means. Temperature and humidity
  from ERA5 (2008 to 2017 climatology); ozone, surface temperature and pressure grid from a nudged CESM run.
- Layer: silica, 5 Tg globally uniform column burden, Gaussian in altitude with 5 km full width at half maximum,
  centred at 55 hPa at all latitudes. Lognormal number distribution, median radius 268 nm, width 1.31, seven size
  nodes, Mie (libRadtran MIEV0), optical constants from the same file as the first batch (silica_refidx_um.txt). Results are per Tg (linear to 2 %).
- Clouds: zonal monthly cloud fraction, liquid and ice path and effective radii on 50 layers. Each column is split in
  12 sub-columns with maximum-random overlap; in-cloud path = grid-mean path / fraction x factor.
  Cloud cases:
    first_batch_clouds            ERA5 clouds, fractions scaled to ERA5 total cover, water x 0.5 (tuned to the shortwave)
    first_batch_cover_minus_0.05  same, total cover lowered by 0.05
    high_cloud_x0.7 / x0.5        first_batch_clouds with the fraction above 440 hPa multiplied by 0.7 / 0.5
    era5_no_cover_scaling         ERA5 clouds, in-cloud path, no cover scaling
    era5_grid_mean_path           ERA5 clouds with the grid-mean path used as in-cloud path
    cesm_clouds                   CESM zonal-mean clouds (no snow)
  The two high_cloud cases bracket the observed window reduction (AIRS: 82.2 all-sky, 99.7 clear, 17.5 %).

Definitions
- Layer effect = flux with the layer minus flux without it, net downward, mW/m2 per Tg.
- Heating above 175 hPa = layer effect at the top minus layer effect at 175 hPa: the flux convergence of the whole
  column above 175 hPa (particles and gases together). The tropopause column uses the CESM tropopause pressure.
- All-sky = mean over the sub-columns.

Files
- disort_lw_by_band.csv         global and four latitude bands, every cloud case
- disort_lw_by_latitude.csv     the same for each of the 12 latitudes, with the temperature at 55 hPa
- layer_temperature_by_month.csv  temperature at 40, 55, 80 hPa, tropopause pressure, surface temperature per column

Not included: the split into absorbed upwelling and emission upward and downward; the flux beyond 100 um; the
shortwave with the longwave-calibrated clouds (the shortwave value of -199 is from the first batch).
