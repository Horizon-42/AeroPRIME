#!/usr/bin/env bash
# Re-fetch the open sources of this folder. Bowring (1976) is paywalled and is not fetched.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p papers
curl -fL -o papers/claessens2019_cartesian_to_geodetic.pdf https://ndownloader.figshare.com/files/62756068
