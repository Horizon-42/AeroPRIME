#!/usr/bin/env bash
# Re-fetch the PDFs this folder holds (2026-10-19). One curl per file; each is checked to start with "%PDF-".
# Existing files are skipped, so the script is safe to re-run. arXiv answers slowly at times: re-run on FAIL.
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
arxiv() { get "$1" "https://arxiv.org/pdf/$2"; sleep 2; }

# --- A. method foundations --------------------------------------------------------------------------
# PPO (Schulman 2017) and GRPO (DeepSeekMath, Shao 2024) are NOT fetched here: ../ppo_stability/download.sh
# already fetches both, and README.md cites them by path.
arxiv GAIL_Ho2016_generative_adversarial_imitation_learning 1606.03476v1
arxiv InstructGPT_Ouyang2022_training_language_models_to_follow_instructions_with_human_feedback 2203.02155v1
# --- B. traffic / driving behaviour models trained by imitation --------------------------------------
arxiv PS-GAIL_Bhattacharyya2018_multi-agent_imitation_learning_for_driving_simulation 1803.01044v1
# --- C. aviation: imitation and RL on air-traffic data -----------------------------------------------
arxiv DeepImitationTP_Bastas2020_data_driven_aircraft_trajectory_prediction_with_deep_imitation_learning 2005.07960v1
arxiv AutonomousATC_Brittain2019_deep_multi-agent_reinforcement_learning_approach 1905.01303v1
# Jiang, Zeng, Lim, Pham, Dhief, Alam, Wang & Wei, SESAR Innovation Days 2024 (no arXiv record)
get DirectToIAF_SID2024_reinforcement_learning_approach "https://www.sesarju.eu/sites/default/files/documents/sid/2024/papers/SIDs_2024_paper_072%20final.pdf"
# --- D. added 2026-10-26 (related-work list #105a) ---
# Sharifi, Zongo & Wei, CVPR Workshops 2026
arxiv LLMDeconfliction_Sharifi2026_fine-tuning_llms_for_cooperative_tactical_deconfliction_of_suas 2603.28561v2
