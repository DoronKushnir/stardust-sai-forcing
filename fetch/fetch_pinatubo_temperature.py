"""fetch_pinatubo_temperature.py -- the public temperature and wind records of the Pinatubo comparison
(scripts/paper2_pinatubo_temperature_series.py), into external_data/pinatubo_temperature/.  No account is needed.
The files are not redistributed here; see data/PROVENANCE.md for the sources and the papers to cite.

  NCEP/NCAR Reanalysis 1 and NCEP-DOE Reanalysis 2, monthly air temperature on pressure levels, 20S-20N (NOAA PSL,
      THREDDS NetCDF Subset Service; fetched in three seven-year requests, a single request is truncated by the server)
  NCEP/NCAR Reanalysis 1 monthly zonal wind, 5S-5N
  the FU Berlin equatorial zonal-wind series (qbo.dat)
  the MSU/AMSU lower-stratosphere channel, tropical monthly anomalies, RSS v4.0 and UAH v6.0

Usage: python fetch/fetch_pinatubo_temperature.py
"""
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "external_data" / "pinatubo_temperature"
NCSS = "https://psl.noaa.gov/thredds/ncss/grid/Datasets/{ds}/Monthlies/pressure/{var}.mon.mean.nc?var={var}&north={n}&south={s}&west=0&east=357.5&horizStride=1&time_start={y0}-01-01T00:00:00Z&time_end={y1}-12-01T00:00:00Z&accept=netcdf"
JOBS = []
for ds, tag in (("ncep.reanalysis", "r1"), ("ncep.reanalysis2", "r2")):
    for y0, y1 in ((1979, 1985), (1986, 1992), (1993, 1999)):
        JOBS.append((NCSS.format(ds=ds, var="air", n=20, s=-20, y0=y0, y1=y1), f"ncep_{tag}_air_20S20N_{y0}_{y1}.nc"))
JOBS += [(NCSS.format(ds="ncep.reanalysis", var="uwnd", n=5, s=-5, y0=1979, y1=1999), "ncep_r1_uwnd_5S5N_1979_1999.nc"),
         ("https://www.geo.fu-berlin.de/met/ag/strat/produkte/qbo/qbo.dat", "qbo.dat"),
         ("https://images.remss.com/msu/graphics/TLS_v40/time_series/RSS_TS_channel_TLS_Tropics_Land_and_Sea_v04_0.txt", "RSS_TS_channel_TLS_Tropics_Land_and_Sea_v04_0.txt"),
         ("https://www.nsstc.uah.edu/data/msu/v6.0/tls/uahncdc_ls_6.0.txt", "uahncdc_ls_6.0.txt")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for url, name in JOBS:
        dst = OUT / name
        if dst.exists() and dst.stat().st_size > 0:
            print("have", name); continue
        req = urllib.request.Request(url, headers={"User-Agent": "fetch-script/1.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as fh:
            fh.write(r.read())
        print("fetched", name, dst.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
