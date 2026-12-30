#!/usr/bin/env bash
# Re-fetch the PDFs this folder holds (2026-10-22; two more 2026-10-23). Existing files are skipped; each download must start with "%PDF-".
# FlightGen cannot be fetched by curl: dl.acm.org answers 403 to non-browser clients. Open the URL in a browser
# and save the PDF under the name below (the paper is open access, CC BY-NC-ND 4.0).
set -u
cd "$(dirname "$0")"
mkdir -p papers
UA='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124 Safari/537.36'

get() { # get <destination stem> <url>
  if [ -s "papers/$1.pdf" ]; then echo "have $1"; return; fi
  if curl -sL -f --retry 2 -A "$UA" -m 120 -o "papers/$1.pdf" "$2" &&
     [ "$(head -c 5 "papers/$1.pdf")" = "%PDF-" ]; then
    echo "OK   $1"
  else
    rm -f "papers/$1.pdf"; echo "FAIL $1  $2"
  fi
}

get UAVPhysicsResidual_Islam2026_physics-guided_residual_learning_for_phase-aware_UAV_trajectory_prediction "https://www.nature.com/articles/s41598-026-67222-5.pdf"
# arXiv version of the SSTD 2025 paper (the ACM page is blocked for curl)
get VesselPINN_Alam2025_physics-informed_neural_networks_for_vessel_trajectory_prediction "https://arxiv.org/pdf/2506.12029"

# author's copy (SDSU site) of the JAIS paper
get UAMPINN_InbarajChen2026_physics-informed_neural_models_for_uncertain_trajectory_prediction_in_urban_air_mobility "https://junchen.sdsu.edu/journals/jais_26_inbaraj_chen.pdf"
get NODEFDM_Jarry2025_a_neural_ode_approach_to_aircraft_flight_dynamics_modelling "https://arxiv.org/pdf/2509.23307"
# CoRL 2021, PMLR vol. 164 (added 2026-10-27)
get PRIME_Song2022_learning_to_predict_vehicle_trajectories_with_model-based_planning "https://proceedings.mlr.press/v164/song22a/song22a.pdf"

f=papers/FlightGen_Zhang2026_controllable_flight_trajectory_generation_with_physics-constrained_diffusion.pdf
[ -s "$f" ] && echo "have $f" || echo "MANUAL $f  <- https://dl.acm.org/doi/pdf/10.1145/3770855.3817965 (browser)"
