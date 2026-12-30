# Wind aloft for the six thesis airports: sources, coverage, access and accuracy (checked 2026-11-20)

This folder records where a wind vector for every observed track point (position, height, time) can come from,
for the six thesis airports KSJC, KSMF, KMSY, KRDU, KSTL and KAUS. The wind is needed for two jobs:
(1) to label observed tracks in air-referenced terms (ground velocity minus wind gives heading and true
airspeed), and (2) to give the model and the simulator a wind field.

How to read it:
- **Quotes are copied** from the named pages and files, each under about 30 words; "…" marks a cut. Each
  quote carries its URL and the page's own date (or "no date shown"). All pages were read on 2026-11-20.
- **"(reading)"** marks a step the source does not state: an estimate, a conclusion from file contents,
  or a judgement.
- **"checked"** marks a fact verified on 2026-11-20 by an anonymous listing or a byte-range read of one
  GRIB2 message (about 0.6 MB). No full model file was downloaded. One MADIS hourly aircraft file (2.2 MB
  compressed) was downloaded to /tmp to count reports; nothing was written into `data/`.
- Our data in short: OpenSky ADS-B tracks (position, ground velocity, geometric and barometric altitude; **no
  heading, no airspeed**), 90 days between 2026-04-30 and 2026-09-21, about 25–60 km around each airport,
  surface to about 4,500 m MSL. The KAUS winter held-out harvest (`data/harvest-heldout-winter/KAUS/tracks/manifest.json`,
  `provenance`) scanned **2025-12-24T18:00Z to 2026-01-29T00:00Z**. Surface wind already exists in `data/metar/<ICAO>/`.
- 4,500 m in the standard atmosphere is about 577 hPa, so "our layer" below means **1013–575 hPa** (reading).

## At a glance

| item | state (2026-11-20) |
|---|---|
| Best gridded source | **HRRR** (3 km, hourly analyses, 40 pressure levels every 25 hPa plus 50 native levels). Files for every hour of our dates exist on AWS and Google, anonymous (§1, checked) |
| Coarser fallback | **RAP** (13 km, hourly, 25 hPa levels), same archive layout on AWS, files ~20× smaller (§1, checked) |
| HRRR/RAP winds | **Grid-relative** (u, v along the Lambert grid axes, not east/north) — checked in the GRIB2 flags; must be rotated (§1.3) |
| Reading cost | GRIB2 messages are whole-CONUS; `.idx` files allow fetching only the wanted messages. HRRR u, v on 1013–575 hPa = 23 MB per hour, ~50 GB for 2,160 hours (§1.4) |
| Tools in `aeroviz` | **None of the GRIB readers is installed** (cfgrib, eccodes, xarray, herbie, pygrib, wgrib2 all absent). `pyproj`, `scipy`, `fsspec` are present (§1.5) |
| ERA5 | 0.25°, hourly, 37 pressure levels; account + token + licence for the CDS; tiny for 6 boxes. Covers our dates (final to 2026-06-30, ERA5T after) (§2) |
| Aircraft observations | **MADIS public archive holds hourly ACARS/AMDAR files for our dates, anonymous.** One hour (2026-06-15 18Z) holds 70–350 wind reports per airport within 60 km below 4,500 m (§3.1, checked) |
| Mode-S EHS (airspeed/heading) | OpenSky's `rollcall_replies_data4` keeps the raw Comm-B payload, undecoded; the project already has Trino access. Whether US receivers hold BDS 5,0/6,0 replies over our airports is **not checked** (§3.2) |
| Expected error | Model analysis vs aircraft: about 2.6–3.0 m/s RMS vector (RAP, 1000–100 hPa); aircraft reports themselves about 1.8 m/s (§5) |

## 1. NOAA HRRR and RAP

### 1.1 What they are and where they are archived

HRRR, <https://rapidrefresh.noaa.gov/hrrr/> (footer date 2024-12-10):

> The HRRR is a NOAA real-time 3-km resolution, hourly updated, cloud-resolving, convection-allowing atmospheric model,

> Radar data is assimilated in the HRRR every 15 min over a 1-h period

The same page points to archives on Google Cloud, AWS and Microsoft Azure (and Utah, NOMADS), described as
covering data since 2014.

AWS Open Data registry, <https://registry.opendata.aws/noaa-hrrr-pds/> (no date shown): buckets
`arn:aws:s3:::noaa-hrrr-bdp-pds` and `arn:aws:s3:::hrrrzarr`; "Archive of HRRR data since 2014."; licence:

> NOAA data disseminated through NODD are open to the public and can be used as desired.

**Checked (anonymous HTTPS listing, `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/?list-type=2&prefix=…`):**

| date | `hrrr.<date>/conus/hrrr.t12z.wrfprsf00.grib2` | `wrfnatf00` | `wrfsfcf00` |
|---|---:|---:|---:|
| 2025-12-24 (KAUS winter start) | 399,247,044 B | 692,386,602 B | 143,151,781 B |
| 2026-01-28 (KAUS winter end) | 383,997,886 B | 674,965,284 B | 138,917,393 B |
| 2026-04-30 (first day) | 394,822,270 B | 678,360,593 B | 143,820,258 B |
| 2026-06-15 | 394,390,009 B | 677,255,296 B | 140,424,976 B |
| 2026-09-21 (last day) | 399,947,301 B | 686,098,142 B | 143,896,814 B |

- All 24 cycles of 2026-06-15 (`t00z` … `t23z`) answer HTTP 200 for `wrfprsf00.grib2.idx` (checked).
- Each cycle holds `wrfprs`, `wrfnat`, `wrfsfc` for f00–f48 (98 objects each incl. `.idx`) and `wrfsubh`
  (checked for 2026-06-15 t12z).
- The Google bucket `high-resolution-rapid-refresh` holds the same object for 2026-06-15 t12z, same size
  394,390,009 B (checked via the GCS JSON API).

RAP on AWS, bucket `noaa-rap-pds` (checked): `rap.<date>/rap.t12z.awp130pgrbf00.grib2` (13 km CONUS
grid 130, pressure levels) is 17,445,260 B for 2026-06-15; `.idx` files answer HTTP 200 for 2025-12-24,
2026-04-30 and 2026-09-21. The full-domain `wrfprsf00` (228 MB) and `wrfnatf00` (299 MB) are there too.
NCEI also lists RAP (data.gov "Rapid Refresh (RAP) [13 km]"; NCEI THREDDS `model-rap130`), but the NCEI
THREDDS catalog did not answer within 120 s on 2026-11-20, so it was not checked. AWS suffices (reading).

### 1.2 Files, levels and wind fields

From the 2026-06-15 t12z `.idx` files (checked):

| file | wind levels (UGRD/VGRD) | other fields we need |
|---|---|---|
| HRRR `wrfprsf00` (708 messages) | 50 … 1000 hPa every 25 hPa, plus 1013.2 hPa, 80 m and 10 m above ground | HGT on the same levels |
| HRRR `wrfnatf00` (1133 messages) | hybrid levels 1–50, plus 80 m and 10 m | PRES and HGT on each hybrid level |
| HRRR `wrfsfcf00` (170 messages) | only 1000, 925, 850, 700, 500, 300, 250 hPa, 80 m, 10 m | — |
| HRRR `wrfsubhf01` | **only 10 m and 80 m**, every 15 min | — |
| RAP `awp130pgrbf00` | 100 … 1000 hPa every 25 hPa, 10 m, 80 m, six 30-hPa boundary layers above ground | HGT |
| RAP `wrfnatf00` | 50 hybrid levels | — |

- The analysis is `f00` (field label `anl` in the `.idx`). Upper-air wind is hourly only: the 15-min
  `wrfsubh` file has 10 m and 80 m wind and nothing above (checked).
- Our layer (1013–575 hPa) has 19 pressure levels in HRRR `wrfprs`, i.e. ~25 hPa ≈ 220–300 m apart
  (reading).
- The HRRR FAQ, <https://rapidrefresh.noaa.gov/faq/HRRR.faq.html> (footer 2024-12-10), lists 51 `eta_levels`
  starting `1.0000, 0.9980, 0.9940, 0.9870, 0.9750`, so the native levels are densest near the ground.
- **Reading: OpenSky's barometric altitude is pressure altitude (standard 1013.25 hPa setting), so the
  pressure of each track point follows from the ISA formula, and winds on pressure levels can be
  interpolated in pressure without the HGT field.** MADIS aircraft heights are pressure altitude too
  (`altitude` units "meter (pressure altitude, msl)", checked in the file).

### 1.3 Grid-relative winds (must be rotated)

The GRIB2 grid section of one HRRR message (UGRD 850 hPa, 2026-06-15 t12z `wrfprsf00`, fetched by byte range,
618,732 B) reads (checked; Lambert conformal template 3.30): Nx 1799, Ny 1059, Dx = Dy = 3 km,
LaD = Latin1 = Latin2 = 38.5°, LoV = 262.5° (−97.5°), and the resolution-and-component flags octet = `0b1000`.
**Bit value 0x08 set means u and v are relative to the grid x/y directions**, not east/north.

The RAP grid 130 message (`awp130pgrbf00`) reads (checked): Nx 451, Ny 337, Dx ≈ 13.545 km, LoV = 265° (−95°),
Latin1 = 25°, flags `0b111000` — also grid-relative.

The HRRR FAQ gives the rotation. Question heading: "Do you have FORTRAN code for converting the u and v wind
components aligned to the HRRR grid … to components with respect to true north (meteorological standard)?"
The code:

> PARAMETER ( ROTCON_P = 0.622515 )
> PARAMETER ( LON_XX_P = -97.5 )
> angle2 = rotcon_p*(olon(i,j)-lon_xx_p)*0.017453

with the comment "ROTCON_P R WIND ROTATION CONSTANT, = 1 FOR POLAR STEREO" "AND SIN(LAT_TAN_P) FOR LAMBERT
CONFORMAL". 0.622515 = sin(38.5°), matching LaD/Latin above. For RAP grid 130 the same formula with
sin(25°) = 0.422618 and −95° applies (reading, from its GRIB2 header; the same constant appears in an old
NOAA RUC forum reply, <https://ruc.noaa.gov/forum/eval_archive/?read=1473>).

Size of the error if one forgets (reading): at KSJC (−121.9°) the HRRR angle is 0.6225 × 24.4° ≈ 15°; at
KRDU (−78.8°) ≈ −12°. A 15 m/s wind turned 15° is a 3.9 m/s vector error — larger than the analysis error itself.

### 1.4 Byte-range subsetting and what it costs

Each `.idx` line is `msg:start_byte:d=YYYYMMDDHH:VAR:level:anl:`; a message ends where the next starts.
An HTTP `Range:` request fetches one message (checked: 850-hPa UGRD = bytes 199857714–200476445).
Herbie docs, <https://herbie.readthedocs.io/en/latest/user_guide/tutorial/search.html> (no date shown):

> Message subsetting is done using the GRIB2 index files.

> Herbie can subset a file by grib message by downloading a byte range of the file.

**A message always covers the whole CONUS grid; the `.idx` cannot cut space.** So the download is per hour,
the same for one airport or six (reading). Sums over the 2026-06-15 t12z `.idx` (checked):

| subset per hour | messages | MB per hour | ×2,160 h (90 days) | + KAUS winter (~850 h) |
|---|---:|---:|---:|---:|
| HRRR `wrfprs` UGRD+VGRD, 1013–575 hPa | 38 | 23.2 | ~50 GB | ~20 GB |
| HRRR `wrfprs` UGRD+VGRD+HGT, 1013–575 hPa | 57 | 37.4 | ~81 GB | ~32 GB |
| HRRR `wrfnat` UGRD+VGRD, hybrid 1–25 | 50 | 45.4 | ~98 GB | ~39 GB |
| HRRR `wrfnat` UGRD+VGRD+HGT+PRES, hybrid 1–25 | 100 | 160.9 | ~350 GB | ~137 GB |
| RAP `awp130pgrb` UGRD+VGRD+HGT, 1013–575 hPa | 54 | 2.3 | ~5 GB | ~2 GB |

(The 2,160 hours assume the six airports share the 90 days; if their days differ, count the union. Reading.)
After cropping, what is kept is small: a 120 km × 120 km box at 3 km is ~40 × 40 cells; 19 levels × 2
components × float32 ≈ 0.24 MB per airport-hour, ~3 GB for six airports × 2,160 h (reading).
At 20–50 MB/s from S3 the 50 GB pass takes roughly 0.3–0.7 h; at 5 MB/s about 3 h (reading).

The packing is GRIB2 data template 5.3 (complex packing with spatial differencing, checked in the HRRR
message), so a real decoder (eccodes or wgrib2) is needed; hand-written decoding is not sensible (reading).

### 1.5 Tools and the `aeroviz` environment

Checked with `conda activate aeroviz` on 2026-11-20 (nothing installed):

| package / tool | present? |
|---|---|
| cfgrib, eccodes (Python), xarray, herbie, pygrib, metpy, netCDF4, h5py, s3fs, boto3, cdsapi | **no** |
| `wgrib2`, `grib_ls` (eccodes CLI), `aws` CLI | **no** |
| pyproj 3.7.2, scipy 1.18.0, pandas 3.0.3, fsspec 2026.4.0 | yes |
| pyopensky 2.16, trino 0.338.0, rs1090 0.6.0 (Mode S decoder), traffic 2.13 | yes |

Reading: reading HRRR needs at least `eccodes` + `cfgrib` (+ `xarray`), or `wgrib2`; `herbie` adds the
`.idx`-driven download. Plain `curl`/`requests` byte ranges work without any of these. Installing is the
user's call; the env rule in the root `CLAUDE.md` ("never install thesis packages into `aviation`") points
the install at `aeroviz` only. MADIS netCDF files open with `scipy.io.netcdf_file` (checked).

## 2. ERA5 (Copernicus CDS)

CDS dataset page, <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=overview>
(publication 2018-06-14, update date 2026-11-20): "Reanalysis: 0.25° x 0.25°", "Hourly", "1000 hPa to 1 hPa",
"37 pressure levels", "1940 to present", format "GRIB", licence "CC-BY licence", and

> ERA5 is updated daily with a latency of about 5 days.

The final release follows the preliminary ERA5T about 2–3 months later (same page).

ECMWF ERA5 documentation, <https://confluence.ecmwf.int/display/CKB/ERA5%3A+data+documentation>
("Last modified on Sept 08, 2026"): native "137 hybrid sigma/pressure (model) levels", HRES "a resolution of
31km, 0.28125 degrees"; pressure levels include 1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700,
650, 600, 550 hPa — **15 levels in our layer, 25 hPa apart only down to 750 hPa, then 50 hPa**.

Access, <https://cds.climate.copernicus.eu/how-to-api> (no date shown): register an account, put
`key: <PERSONAL-ACCESS-TOKEN>` in `~/.cdsapirc`, and

> One must agree to the Terms of Use of a dataset before downloading any data out of it.

Size (reading): a 1.5° × 1.5° box is 7 × 7 points; 15 levels × 3 fields (u, v, z) × 24 h × 90 days ≈ 4.8 M
values per airport, ~29 M for six, i.e. a few tens of MB as GRIB. The cost is CDS queue time, not bytes.
ERA5 u/v are east/north components on a regular lat/lon grid — no rotation (reading, standard for ECMWF
regular-grid output). Note: 0.25° ≈ 28 km, about the radius of our area, so ERA5 resolves the box mean,
not sea-breeze or terrain flow at KSJC/KSMF (reading).

Anonymous alternative, Google's ARCO-ERA5 Zarr `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`
(checked `.zattrs`: `"valid_time_stop": "2026-06-30"`, `"valid_time_stop_era5t": "2026-11-13"`, last updated
2026-11-19). It covers our dates, but one chunk is one hour × 37 levels × the whole globe (checked `.zarray`:
chunks `[1, 37, 721, 1440]`, one u chunk = 117.7 MB). u + v + z ≈ 350 MB per hour, ~760 GB for 2,160 hours —
far more than HRRR (reading). The CDS is the sensible ERA5 route.

## 3. Aircraft-derived observations

### 3.1 AMDAR/ACARS via NOAA MADIS

MADIS restrictions page, <https://madis.ncep.noaa.gov/madis_restrictions.shtml> ("Last updated 24 May 2017"):

> Aircraft data is proprietary to the airlines providing the data.

> Redistribution, including web displays, of real-time data is prohibited.

> Archived data is available without restriction.

**Checked:** the public archive `https://madis-data.ncep.noaa.gov/madisPublic1/data/archive/YYYY/MM/DD/point/acars/netcdf/`
lists one gzip netCDF per hour (`20260615_0000.gz` … `_2300.gz`, 0.8–2.2 MB each, ~40 MB per day); the
directories for 2025-12-24, 2026-01-28, 2026-04-30 and 2026-09-21 all answer HTTP 200. Files appear about
12.6 h after their hour (listing timestamps), i.e. the public archive is delayed, not real-time (reading).
The same day directory also holds `profiler/`, `raob/` and `radiometer/`.

One file, `20260615_1800.gz` (checked with `scipy.io.netcdf_file`): 45,993 reports; `windSpeed` "meter/sec",
`windDir` "degree_true", `altitude` "meter (pressure altitude, msl)", `timeObs` seconds since 1970 spread over
the hour, QC fields `windSpeedQCR`/`windDirQCR`/`…DD`, anonymised `tailNumber`. Reports within 60 km of each
airport, below 4,500 m, with a valid wind, in that single hour (airport points approximate):

| KSJC | KSMF | KMSY | KRDU | KSTL | KAUS |
|---:|---:|---:|---:|---:|---:|
| 348 | 266 | 70 | 77 | 127 | 271 |

Reading: these are the direct in-situ measurements of the wind we want, at our airports and heights, many
per hour (mostly ascents and descents of reporting airlines). They are what HRRR/RAP assimilate, so they are
**not an independent check** of HRRR analyses, but they are an independent check of the hourly time
interpolation and of a model field that did not assimilate them (e.g. ERA5 at the same point is also fed by
them — still not independent). Accuracy, NOAA AMDAR FAQ <https://amdar.ncep.noaa.gov/faq.shtml> ("Last updated
19 April 2017"): "Estimated wind vector accuracy - 1.8 m/s" (Benjamin, Schwartz and Cole 1999); the FAQ also
says the data "can be freely used by anyone for any purpose."

### 3.2 Mode-S EHS from OpenSky (airspeed and heading registers)

OpenSky Trino page, <https://openskynetwork.github.io/opensky-api/trino.html> (no date shown; latest dated item
a processing change from 2026-08-14):

> This service is available to university-affiliated researchers, governmental organisations, and aviation authorities

> The raw Comm-B register payload is retained in `message`; its BDS register contents are not decoded into separate columns.

That is the table `rollcall_replies_data4`. Its retention: "Other tables contain data for fewer years." (only
`state_vectors_data4` is unlimited). `df18_data4` has a decoded `airspeed` column, "Airspeed in knots; interpret
using istrueairspeed." — this is the ADS-B airborne-velocity subtype 3/4, which aircraft send only when no
ground-referenced velocity is available, so it is rare (reading).

What our tracks hold: the OpenSky state vector `true_track` is "True track in decimal degrees clockwise from north"
and `velocity` is "Velocity over ground in m/s" (<https://openskynetwork.github.io/opensky-api/rest.html>, no date
shown) — ground track, not heading (the Trino page calls the column `heading`).

- The harvest already uses pyopensky's Trino client (`data_pipe/trajectory_data_process/acquisition/opensky_history.py`),
  so the account has historical access (reading: that access covers `rollcall_replies_data4` too, not checked).
- **Not checked:** whether OpenSky receivers near our airports record Comm-B replies with BDS 5,0 (track and turn:
  true airspeed, true track, roll) and BDS 6,0 (heading and speed: magnetic heading, IAS, Mach), and how many.
  EHS replies exist only when a ground radar interrogates for them. In Europe, EHS is mandated (EU 2023/1770,
  via SKYbrary <https://skybrary.aero/node/34943>); I found no US rule mandating EHS interrogation (reading:
  US density may be far lower than in Europe; one Trino query per airport-day would settle it).
- Decoding: `rs1090` 0.6.0 (installed) is a Mode S decoder; whether it decodes BDS 5,0/6,0 was not checked.
  `pyModeS` is not installed.

### 3.3 Wind from surveillance data (TU Delft) and from ADS-B alone

Sun, Vû, Ellerbroek, Hoekstra, "Weather field reconstruction using aircraft surveillance data and a novel
meteo-particle model", PLOS ONE 13(10): e0205029, 3 Oct 2018, <https://pmc.ncbi.nlm.nih.gov/articles/PMC6169967/>:
true airspeed is "transmitted in Mode-S Comm-B BDS 5,0 message"; IAS and Mach are "transmitted in Mode-S Comm-B
BDS 6,0 message"; the airspeed data are "generated by selective interrogations (Mode-S) from the secondary
surveillance radar." Result:

> the wind error decreases around 67%, from around 4 m/s in the GFS model to around 1.3 m/s in the MP model.

(Table 3: MAE 3.92 m/s GFS vs 1.30 m/s MP, Netherlands data.) Code: `junzis/meteo-particle-model` on GitHub.
Reading: the method needs EHS airspeed and heading; with ADS-B alone (ground velocity only) it has no input.

EMADDC, de Haan et al., "EMADDC: high-volume, high-quality, and timely wind and temperature observations from
aircraft surveillance data (Mode-S EHS)", AMT 18, 3341, 22 July 2025, <https://amt.copernicus.org/articles/18/3341/2025/>:
it "requires both BDS5.0 and BDS6.0 to be interrogated and the aircraft to respond"; against ECMWF-IFS,
"around 2.5 m s−1 in standard deviation, with a small bias of 0.3 m s−1", rising "from 2.2 m s−1 near the
surface to 2.8 m s−1 at a height of 11 km"; for wind, "both AMDAR and EMADDC perform equally well."

ADS-B alone: Delahaye and Puechmorel, "TAS and wind estimation from radar data" (HAL hal-00938201,
<https://hal.archives-ouvertes.fr/hal-00938201>): with position data only, wind can be estimated only if
trajectories contain one or two turns, depending on how many aircraft are in the area (paraphrase of the
abstract; no error figure found). Reading: this assumes constant true airspeed through the turn — the very
quantity we want to label — so it is circular for labelling and gives only a local mean wind.

### 3.x Measured 2026-11-20: Mode-S EHS replies at our airports (OpenSky `rollcall_replies_data4`)

Query: `pyopensky.Trino.rawdata(start, stop, icao24=<aircraft of the harvest's tracks ending in that hour>)` (a
`bounds=` query returns nothing on this table), 2026-05-14 18:00–19:00 UTC; decoded with `rs1090.decode`; a reply is
"inside" when its time lies within that aircraft's harvest track (the 30 km crop). Files: `/tmp/modes/` (not kept).

| Airport | aircraft with tracks | aircraft with replies | replies | replies inside a track | inside: BDS 5,0 / 6,0 / 4,4 |
|---|---|---|---|---|---|
| KRDU | 85 | 33 | 9,680 (757 Comm-B) | 1 | 0 / 0 / 0 |
| KSJC | 151 | 134 | 31,130 | 13,126 | 4 / 0 / 0 (at 1.2–2.0 km) |

Outside the crop (en route, high) BDS 5,0 and 6,0 do occur (KRDU: 159 each in the hour, e.g. at FL330). Inside the
terminal area the replies are almost all surveillance replies (altitude, identity) without the EHS registers.
(reading) The terminal radars around these airports do not interrogate BDS 5,0/6,0, so OpenSky cannot hear them there;
Mode-S-derived wind is not available for our approach and departure tracks, and the wind must come from a model
analysis (HRRR/RAP) checked against MADIS aircraft reports.

### 3.y Measured 2026-11-20: METAR surface wind and MADIS hourly profiles against MADIS reports

14 train days (every 4th of the 53 train days of `day_split_20260924.json`, 2026-05-01 … 09-19), all 24 hours,
MADIS public ACARS/AMDAR files (336 files, 555 MB, `/tmp/madis/`, not kept); reports within 60 km of each airport
reference point, below 4,500 m above the field (pressure altitude minus an approximate field elevation), QC `windDirDD`
/ `windSpeedDD` in V/S/C. Scripts `/tmp/madis/compare.py`, `/tmp/madis/profile_cv.py` (one-off).

**METAR as the wind aloft** (the airport's latest METAR within 75 min; 222,892 reports): vector RMS of
(aircraft − METAR) wind, and of the aircraft wind against no wind at all; "fit" = one complex factor per band (scale and
rotation of the METAR wind, all airports): the best any fixed profile on the METAR wind can do.

| height above field | n | median wind speed aloft (m/s) | median METAR speed (m/s) | RMS METAR | RMS fitted profile | RMS no wind |
|---|---:|---:|---:|---:|---:|---:|
| 0–300 m | 29,013 | 4.1 | 3.6 | 3.69 | 3.61 | 5.16 |
| 300–1000 m | 76,288 | 4.6 | 3.6 | 5.39 | 5.34 | 6.49 |
| 1000–2000 m | 42,474 | 5.1 | 3.6 | 6.74 | 6.44 | 6.97 |
| 2000–3000 m | 32,384 | 6.2 | 3.6 | 8.03 | 7.66 | 7.94 |
| 3000–4500 m | 39,890 | 7.2 | 3.6 | 9.50 | 9.38 | 9.83 |

Reading: above about 1 km the surface wind tells almost nothing about the wind aloft (its error equals assuming no
wind), and no fixed profile repairs it. METAR alone is no wind source for labelling; a simulator that starts from it
must draw a random part of about 5–9 m/s RMS.

**An hourly MADIS profile as the wind** (each report against the vector mean of the other reports of its airport
within ±30 min and ±250 m, those within ±3 min left out — likely the same aircraft; 299,798 reports): covered (has
such neighbours) 96–99 % per band, vector RMS 2.43–2.48 m/s in every band (per airport 2.10–2.72; KRDU covered 84 %).
That RMS holds the report's own error (≈ 1.8 m/s, NOAA) and the neighbours'; the profile's own error is then about
1.5 m/s (reading). Airport-hours with ≥ 10 reports below 4,500 m: 258–300 of 336 (77–89 %; the empty hours are mostly
night, when our tracks are few too).

Reading: an hourly per-airport profile from MADIS is as good as or better than the HRRR figures of §5, needs no GRIB
tools (scipy reads it), and is small (only the reports near the six airports are kept). Recommended as the wind for
labelling and for the simulator; HRRR/RAP only to fill the empty hours if needed.

**Decided (the user, 2026-11-20): the wind source is MADIS** (hourly per-airport profiles from the aircraft reports).

## 4. Radiosondes and wind profilers (brief)

Nearest active IGRA radiosonde stations (checked against `igra2-station-list.txt` from NCEI, last year 2026;
distances from approximate airport points):

| airport | nearest | km | second | km |
|---|---|---:|---|---:|
| KSJC | Oakland USM00072493 | 50 | Reno | 308 |
| KSMF | Oakland | 119 | Reno | 183 |
| KMSY | Slidell USM00072233 | 56 | Jackson | 259 |
| KRDU | Greensboro USM00072317 | 107 | Blacksburg | 207 |
| KSTL | Lincoln IL USM00074560 | 179 | Springfield MO | 314 |
| KAUS | Corpus Christi USM00072251 | 269 | Fort Worth | 296 |

Twice daily (00Z, 12Z): two profiles a day cannot label tracks flown at other hours; useful at most as an
independent check at OAK and LIX (reading). Fovell and Gallagher (Weather and Forecasting, Dec 2020,
<https://www.atmos.albany.edu/facstaff/rfovell/NWP/2020-fovell-gallagher.pdf>) found radiosonde wind "contaminated
by processing" below ~250 m AGL. MADIS also archives `profiler/` data (not inspected); NEXRAD VAD wind profiles
(radars near every airport) are another option, not examined here (reading).

## 5. Reported accuracy of RAP/HRRR winds

- **RAP vs aircraft, 1000–100 hPa, CONUS** (Benjamin et al. 2016, "A North American Hourly Assimilation and Model
  Forecast Cycle: The Rapid Refresh", Monthly Weather Review 144, Fig. 6; copy
  <https://ciglr.seas.umich.edu/wp-content/uploads/2017/09/Benjamin_etal.pdf.pdf>): RMS vector wind error read from
  the figure, May 2013–Nov 2014, 30-day means: **analysis (0 h) about 2.6–3.0 m/s**, 1-h forecast about 3.3–3.9 m/s,
  12-h forecast about 4.6–5.5 m/s (values read off the plot; higher in the cold season). Caption:

  > as verified against hourly aircraft observations for durations of 0 h (analysis—green), 1 h (red), 3 h (blue), 6 h

  The analysis has assimilated these same aircraft reports, so 2.6–3.0 m/s is a fit, not an independent error (reading).
- **RAP vs radiosondes by level** (same paper, Fig. 7, Jan–Oct 2015): 1-h forecast RMS vector error about 3.0–3.5 m/s
  in 1000–600 hPa (read off the plot).
- **HRRR vs Doppler lidar, low-level wind speed** (Banta et al. 2021, "Doppler Lidar Evaluation of HRRR Model Skill at
  Simulating Summertime Wind Regimes in the Columbia River Basin during WFIP2", Weather and Forecasting, Dec 2021,
  <https://par.nsf.gov/servlets/purl/10313878>):

  > For the large-scale pressure gradient regimes, HRRR had wind speed biases of ∼1 m s−1 and RMSEs of 2–3 m s−1.

  and, for sea-breeze-type thermally forced regimes, errors "reaching twice as big". Reading: KSJC and KSMF sit in
  marine-intrusion flow, the case where HRRR is worst.
- **HRRR vs radiosondes in the lowest 1 km** (Fovell and Gallagher 2020, above): biases small at analysis time above
  ~250 m AGL, "Wind biases were positive through the layer" by the 24-h forecast; no RMS vector number.
- **Not found:** a NOAA or peer-reviewed RMS vector error of HRRR analyses against aircraft in the lower troposphere.
  Dowell et al. 2022 (HRRR Part I, WAF, doi 10.1175/WAF-D-21-0151.1) describes the system; Part II (James et al. 2022)
  verifies reflectivity, precipitation and surface fields. Reading: HRRR analysis wind should be no worse than RAP's
  ~2.6–3 m/s, since HRRR assimilates the same aircraft data on a finer grid.

What this means for labelling (reading): a wind error ε turns into an airspeed error of up to ε and a heading error of
about ε / TAS. With ε = 2.5–3 m/s and approach TAS 70–100 m/s, heading errors are about 1.5–2.5°, airspeed errors
2.5–3 m/s (about 5–6 kt). Interpolating linearly between hourly analyses adds error in fast-changing weather
(fronts, sea-breeze onset, convection) that this estimate does not include.

## 6. Summary table

| source | resolution (space / time / levels in 0–4.5 km) | covers our dates? | access | what it costs us to read | expected wind error |
|---|---|---|---|---|---|
| HRRR `wrfprs` f00 | 3 km / hourly / 19 levels, 25 hPa | **yes**, every hour (checked) | anonymous AWS / Google | 50 GB download (u, v) for 90 days + 20 GB winter; eccodes/cfgrib to install; rotate winds | ~2.5–3 m/s vector (reading, from RAP); worse in sea-breeze regimes |
| HRRR `wrfnat` f00 | 3 km / hourly / ~25 hybrid levels | yes | same | 100–350 GB; needs PRES/HGT per level | as above, better near ground |
| RAP `awp130pgrb` f00 | 13 km / hourly / 19 levels, 25 hPa | yes (checked) | anonymous AWS | ~5 GB + 2 GB; same tools; rotate winds | 2.6–3.0 m/s vs aircraft (analysis, fitted) |
| ERA5 pressure levels | 0.25° (~28 km) / hourly / 15 levels | yes (final to 2026-06-30, ERA5T after) | CDS account + token + licence | tens of MB; queue time; cdsapi to install; east/north already | not measured here; coarser than RAP (reading: ≥3 m/s near airports) |
| MADIS ACARS/AMDAR | point reports / irregular, ~70–350 per hour per airport < 4.5 km | yes (checked) | anonymous public archive | ~40 MB/day, ~3.6 GB for 90 days; scipy reads it | ~1.8 m/s (vector, NOAA FAQ) |
| OpenSky EHS (BDS 5,0/6,0) | per aircraft / seconds | unknown for US airports | Trino (project has access) | queries + decoding; density unchecked | 1.3–2.5 m/s (European studies) |
| Radiosondes (IGRA) | 50–270 km away / 12-hourly | yes | anonymous NCEI | trivial | point measurement, small error (not quantified here); unreliable below ~250 m AGL |

## 7. Recommendation (reading)

- **Simulator and model wind field: HRRR `wrfprsf00`, UGRD + VGRD on 1013–575 hPa, every hour of the flight days**,
  fetched by `.idx` byte ranges, cropped to one box per airport and stored once (float32, ~3 GB). Rotate to east/north
  with `angle = 0.622515 × (lon + 97.5°)` at grid-cell longitude. Interpolate in pressure using the track's barometric
  (pressure) altitude, so no HGT is needed, and linearly in time between hourly analyses. RAP is the cheap stand-in
  for a first pass (same code, 1/10 of the bytes), not the final source: 13 km does not resolve the Bay Area and
  Sacramento valley flows.
- **Labelling observed tracks: the same HRRR field**, because it gives a wind at every point and every time, and
  the label error (≈ 2.5–3 m/s, ≈ 2° of heading) should be stated with every air-referenced word. **Use MADIS aircraft
  reports at the same airports to measure that error directly** (HRRR at each report's place and time, minus the report,
  RMS by height and airport) — a cheap, local number instead of a CONUS average. It is not fully independent (HRRR
  assimilated them), so also read it on hours between analyses (e.g. reports at :30 against the time-interpolated field).
- **Do not depend on Mode-S EHS** until one Trino query shows that BDS 5,0/6,0 replies exist in volume over US airports;
  if they do, they are the only source of a measured heading and airspeed per flight and would beat any model wind
  for labelling.
- **ERA5** only if the user wants a reanalysis for comparability with European work; at 0.25° it is too coarse for the
  approach area. Radiosondes are not needed.
- Tools to install (user's decision): `eccodes` + `cfgrib` + `xarray` (conda-forge) and optionally `herbie`, into
  `aeroviz` only.
