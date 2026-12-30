#!/bin/bash
# The terrain data of the terrain mask plan (notes/flow_and_terrain_mask.zh.md
# §2.2): for each airport, the USGS 3DEP 1 arc-second DEM tiles of a box of R_KM around the airport.json reference
# point (TNM API), mosaicked and cropped (Float32, DEFLATE), and the verified FAA DOF obstacles within R_KM (one state
# file each, merged). Writes data/airports/<ICAO>/terrain-floor/ (never the frontend's local-terrain/); a tile already
# downloaded is kept. Run from the repo root with the thesis env active (gdalbuildvrt, gdal_translate):
#
#   learning/ts_transformer/diagnostics/fetch_terrain_floor.sh [ICAO ...]
#
# Ran 2026-11-21 for KMSY KRDU KSJC KSMF KSTL KAUS (each directory's README.md records the tiles).
set -euo pipefail
R_KM=35
DOF_DIR=data/DOF/DOF_260412
TNM_DATASET="National%20Elevation%20Dataset%20(NED)%201%20arc-second%20Current"
declare -A DOF=([KMSY]="22-LA" [KRDU]="37-NC" [KSJC]="06-CA" [KSMF]="06-CA" [KSTL]="29-MO 17-IL" [KAUS]="48-TX")
airports=("$@")
[ ${#airports[@]} -gt 0 ] || airports=(KMSY KRDU KSJC KSMF KSTL KAUS)

for ap in "${airports[@]}"; do
  [ -n "${DOF[$ap]:-}" ] || { echo "no DOF state file named for $ap" >&2; exit 1; }
  out=data/airports/$ap/terrain-floor
  mkdir -p "$out/sources"
  bbox=$(python -c "
import json, math
a = json.load(open('data/airports/$ap/airport.json'))
dlat = $R_KM / 111.32; dlon = $R_KM / (111.32 * math.cos(math.radians(a['lat'])))
print(f\"{a['lon'] - dlon:.5f},{a['lat'] - dlat:.5f},{a['lon'] + dlon:.5f},{a['lat'] + dlat:.5f}\")")
  curl -s --fail --max-time 120 \
    "https://tnmaccess.nationalmap.gov/api/v1/products?datasets=$TNM_DATASET&bbox=$bbox&prodFormats=GeoTIFF&outputFormat=JSON" \
    > "$out/sources/tnm_query.json"
  python -c "
import json
for item in json.load(open('$out/sources/tnm_query.json'))['items']:
    print(item['downloadURL'])" > "$out/sources/urls.txt"
  while read -r url; do
    tile=$out/sources/$(basename "$url")
    [ -s "$tile" ] || curl -s --fail --max-time 900 -o "$tile" "$url"
  done < "$out/sources/urls.txt"
  IFS=, read -r west south east north <<< "$bbox"
  gdalbuildvrt -q "$out/sources/mosaic.vrt" "$out"/sources/USGS_1_*.tif
  gdal_translate -q -projwin "$west" "$north" "$east" "$south" -ot Float32 -co COMPRESS=DEFLATE \
    "$out/sources/mosaic.vrt" "$out/dem_1as_r${R_KM}km.tif"

  parts=()
  for state in ${DOF[$ap]}; do
    ./py -m airport_data.preprocess_obstacles --input "$DOF_DIR/$state.Dat" --airport-code "$ap" --radius-km $R_KM \
      --output "$out/obstacles_$state.geojson" > /dev/null
    parts+=("$out/obstacles_$state.geojson")
  done
  python -c "
import json, sys
features = [f for path in sys.argv[2:] for f in json.load(open(path))['features']]
json.dump({'type': 'FeatureCollection', 'features': features}, open(sys.argv[1], 'w'))
print(sys.argv[1], len(features), 'obstacles')" "$out/obstacles_r${R_KM}km.geojson" "${parts[@]}"
  rm -f "${parts[@]}"
  echo "$ap box $bbox, $(wc -l < "$out/sources/urls.txt") tiles"
done
