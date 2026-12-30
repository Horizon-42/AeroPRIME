#!/usr/bin/env bash
# Download the raw terrain data of the airports from USGS The National Map. The snapshot does not hold it
# (15 GB): the frontend's terrain (data/airports/<ICAO>/local-terrain/heightmap) is in the snapshot, and nothing
# else reads the raw data. Download it only to rebuild a heightmap.
#
#   scripts/download_terrain_sources.sh [--rebuild] [airports, default: KAUS KMSY KRDU KSJC KSMF KSTL]
#
# Without --rebuild: the 1 m DEM GeoTIFFs (and KRDU's lidar point cloud for its DSM) within 5 km of each airport,
#   into data/usgs_tnm_elevation/<ICAO>/ (about 9 GB for the six airports), with a manifest of every product.
# With --rebuild: then also data/airports/<ICAO>/local-terrain/sources/ (the normalised GeoTIFFs, about 6.5 GB)
#   and a new heightmap in place of the snapshot's. Needs GDAL (gdalinfo, gdalwarp), PDAL for KRDU's DSM, and Node.
#
# USGS adds products over time: a query today can return more tiles than the 2026 download, so a rebuilt heightmap
# can differ from the snapshot's. The CYVR, CYLW and CYYC terrain comes from other sources and is not covered.
set -euo pipefail
REBUILD=0
if [ "${1:-}" = --rebuild ]; then REBUILD=1; shift; fi
AIRPORTS=("${@:-KAUS KMSY KRDU KSJC KSMF KSTL}")
AIRPORTS=(${AIRPORTS[*]})

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/lib/activate_env.sh
aeroviz_activate_env
export PYTHONUNBUFFERED=1

for icao in "${AIRPORTS[@]}"; do
  product=dem
  [ "$icao" = KRDU ] && product=both          # KRDU's published terrain is the DSM of its lidar point cloud
  echo "== $icao: USGS $product within 5 km"
  ./py -m tnm_elevation_downloader.download_tnm_elevation "$icao" --product "$product"
done

if [ "$REBUILD" = 1 ]; then
  for tool in gdalinfo gdalwarp node; do
    command -v "$tool" >/dev/null || { echo "error: --rebuild needs $tool on PATH" >&2; exit 1; }
  done
  for icao in "${AIRPORTS[@]}"; do
    echo "== $icao: local-terrain sources and heightmap"
    ./py apps/frontend/python/preprocess_usgs_tnm_terrain.py --airport "$icao"
  done
fi
echo "done: data/usgs_tnm_elevation/"
