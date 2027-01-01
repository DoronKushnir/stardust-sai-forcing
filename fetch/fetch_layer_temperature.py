"""fetch_layer_temperature.py -- the zonal-mean temperature climatology of the lower stratosphere used for the
temperature of the aerosol layer (scripts/paper2_layer_temperature.py), into external_data/layer_temperature/.
No account is needed.  The file is not redistributed here; see data/PROVENANCE.md for the source and the paper to cite.

  NCEP/NCAR Reanalysis 1 (CDAS-1), monthly temperature on pressure levels, January 1991 to December 2020,
  100 to 20 hPa, zonal mean, monthly climatology (IRI/LDEO Climate Data Library)

Usage: python fetch/fetch_layer_temperature.py
"""
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "external_data" / "layer_temperature"
URL = ("https://iridl.ldeo.columbia.edu/SOURCES/.NOAA/.NCEP-NCAR/.CDAS-1/.MONTHLY/.Intrinsic/.PressureLevel/.temp/"
       "T/(Jan%201991)/(Dec%202020)/RANGE/P/(100)/(20)/RANGE/%5BX%5Daverage/yearly-climatology/data.nc")
NAME = "iri_cdas1_temp_clim_1991_2020.nc"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / NAME
    if dst.exists() and dst.stat().st_size > 0:
        print("have", NAME); return
    req = urllib.request.Request(URL, headers={"User-Agent": "fetch-script/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as fh:
        fh.write(r.read())
    print("fetched", NAME, dst.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
