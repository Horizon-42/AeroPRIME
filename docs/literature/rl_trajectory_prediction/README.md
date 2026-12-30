# Reinforcement learning for trajectory prediction — reading list (2026-10-19)

**Question.** Has reinforcement learning (RL) or imitation learning been used for **aircraft trajectory
prediction**, and which papers are the best sources for the two-tier model's closed-loop RL
post-training (a prior pretrained on recorded tracks, then trained further through the executor)?

**How this was made.** Web and arXiv searches on 2026-10-19 (RL + aircraft trajectory prediction,
imitation learning / GAIL + terminal airspace, GRPO / PPO fine-tuning of trajectory models, RL for
arrival sequencing), plus a scan of the PDFs already in this repository. **Reading depth: abstract,
first page and the data/setup sections only. No paper here was read in full.**

## At a glance

- **No aviation paper RL-post-trains a pretrained trajectory predictor.** The search turned up none that
  combines RL or a learned reward with ADS-B trajectory prediction, and none that uses PPO, DPO or GRPO
  for that task. (Searches are not proof of absence.)
- **The recipe exists outside aviation.** Pretrain a next-token motion model, then fine-tune it in closed
  loop with RL and rule rewards: Plan-R1 (ICLR 2026), SMART-R1 (ICLR 2026), Peng et al. (ECCV 2024),
  RLFTSim (CVPR 2026), R1Sim, ShipTraj-R1 (ship tracks, GRPO). All are already in sibling folders (table
  below). `../trajectory_as_language/README.md` records that CAT-K (closed-loop supervised fine-tuning)
  beats a 14× model scale-up and that a full GRPO stage on top of it buys +0.0001.
- **Aviation RL / imitation work is of a different kind.** One paper writes trajectory prediction itself as
  imitation learning (Bastas 2020, GAIL per flight cluster, en route). The rest learn a control policy from
  scratch in a simulator (Brittain 2019, Groot 2022, Vouros 2022, Li 2025) or learn route advice (Jiang 2024).

## 1. Fetched here (7 PDFs)

| source | what it is (abstract / setup) | relation to ours (reading) |
|---|---|---|
| Bastas, Kravaris & Vouros, "Data Driven Aircraft Trajectory Prediction with Deep Imitation Learning", arXiv 2005.07960 (2020; no venue on the PDF) | Trajectory prediction as imitation learning: behavioural-cloning pre-training, then one GAIL policy per trajectory cluster, with clustering + classification in a pipeline. Radar tracks Barcelona → Madrid, 528 trajectories (478 train / 50 test), K = 2 clusters; predicts to the destination | The only aviation paper found that frames prediction itself as imitation / IRL. En route, one city pair, small data |
| Brittain & Wei, "Autonomous Air Traffic Controller: A Deep Multi-Agent Reinforcement Learning Approach", arXiv 1905.01303 (2019) | A2C with the PPO loss; multi-agent conflict resolution at intersections and merge points of an en-route sector, in the BlueSky simulator | Learns from scratch in simulation; no recorded tracks, no pretrained prior |
| Jiang, Zeng, Lim, Pham, Dhief, Alam, Wang & Wei, "Direct-to Initial Approach Fix: A Reinforcement Learning Approach for Conflict-Free Arrival Sequencing in a Multi-Airport System", SESAR Innovation Days 2024 | PPO suggests direct-to routes for arrivals in the Tianjin TMA; uses historical arrival trajectories; reports 82 % less RL training time | The nearest aviation RL case to our terminal-area setting, but it outputs route advice, not a trajectory |
| Ho & Ermon, "Generative Adversarial Imitation Learning", arXiv 1606.03476 (NeurIPS 2016) | The GAIL method | Method source for Bastas 2020 and PS-GAIL |
| Bhattacharyya, Phillips, Wulfe, Morton, Kuefler & Kochenderfer, "Multi-Agent Imitation Learning for Driving Simulation", arXiv 1803.01044 (2018; no venue on the PDF) | PS-GAIL: parameter-sharing GAIL with TRPO for interacting drivers | Multi-agent imitation of recorded traffic |
| Ouyang et al., "Training language models to follow instructions with human feedback" (InstructGPT), arXiv 2203.02155 (NeurIPS 2022) | Supervised fine-tuning, a reward model, then PPO | The RLHF pipeline that TrafficRLHF (below) follows in kind |
| Sharifi, Zongo & Wei, "Fine-Tuning Large Language Models for Cooperative Tactical Deconfliction of Small Unmanned Aerial Systems", CVPR Workshops 2026, pp. 1067–1076, arXiv 2603.28561 (added 2026-10-26) | LoRA supervised fine-tuning of Qwen-Math-7B on rule-generated BlueSky data, then GRPO; discrete tactical actions; evaluated in closed-loop simulation | The nearest aviation case of supervised then GRPO with closed-loop evaluation; small UAS, and the prior's data comes from simulator rules, not recorded tracks |

NeurIPS venues for Ho & Ermon and Ouyang et al. are from general knowledge; the arXiv PDFs do not print them.

## 2. Cited by path (not re-downloaded)

| source | path |
|---|---|
| PPO (Schulman et al. 2017) | `../ppo_stability/papers/Schulman_2017_Proximal_Policy_Optimization_arXiv1707.06347v2.pdf` |
| GRPO / DeepSeekMath (Shao et al. 2024) | `../ppo_stability/papers/Shao_2024_DeepSeekMath_GRPO_arXiv2402.03300v3.pdf` |
| Plan-R1 (Tang et al., ICLR 2026) | `../controller_instruction_learning/papers/Plan-R1_Tang2025_safe_and_feasible_trajectory_planning_as_language_modeling.pdf` |
| ShipTraj-R1 (Zhan et al., PAKDD 2026) | `../controller_instruction_learning/papers/ShipTraj-R1_Zhan2026_reinforcing_ship_trajectory_prediction_in_llms_via_grpo.pdf` |
| SMART-R1 (Pei et al., ICLR 2026) | `../multi_agent_interaction/papers/SMART-R1_Pei2025_advancing_multi-agent_traffic_simulation_via_r1-style_reinforcement_fine-tuning.pdf` |
| RLFTSim (Ahmadi et al., CVPR 2026) | `../multi_agent_interaction/papers/RLFTSim_Ahmadi2026_realistic_and_controllable_multi-agent_traffic_simulation_via_rl_fine-tuning.pdf` |
| RL fine-tuning for driving (Peng et al., ECCV 2024) | `../multi_agent_interaction/papers/RLFT_Peng2024_improving_agent_behaviors_with_rl_fine-tuning_for_autonomous_driving.pdf` |
| R1Sim (Wang et al. 2026) | `../trajectory_as_language/papers/R1Sim_Wang2026_learning_rollout_from_sampling_an_r1-style_tokenized_traffic_simulation_model.pdf` |
| TrafficRLHF (Cao et al. 2023) | `../trajectory_as_language/papers/TrafficRLHF_Cao2023_reinforcement_learning_with_human_feedback_for_realistic_traffic_simulation.pdf` |
| CtRL-Sim (Rowe et al., CoRL 2024) | `../trajectory_as_language/papers/CtRLSim_Rowe2024_reactive_and_controllable_driving_agents_with_offline_reinforcement_learning.pdf` |
| D2MAV-A (Brittain, Yang & Wei 2020) | `../multi_agent_interaction/papers/D2MAV-A_Brittain2020_deep_multi-agent_rl_approach_to_autonomous_separation_assurance.pdf` |
| Relative-state transformer MARL (Groot et al. 2022) | `../multi_agent_interaction/papers/RelStateTransformer_Groot2022_relative_state_transformer_models_for_marl_in_air_traffic_control.pdf` |
| Automating the resolution of flight conflicts (Vouros et al. 2022) | `../controller_instruction_learning/papers/DRLConflicts_Vouros2022_automating_the_resolution_of_flight_conflicts_drl_in_service_of_atcos.pdf` |
| Diffusion-RL conflict resolution (Li et al. 2025) | `../controller_instruction_learning/papers/DiffusionRL-CDR_Li2025_diffusion-rl_based_air_traffic_conflict_detection_and_resolution.pdf` |
| Online action-stacking for ATC RL (Carvell et al. 2026) | `../multi_agent_interaction/papers/ActionStacking_Carvell2026_online_action-stacking_improves_rl_performance_for_air_traffic_control.pdf` |

## 3. Found but not fetched

| source | why not |
|---|---|
| "Learning human-like decisions for flight approach: Environment and an imitation learning method" (*Transportation Research Part C*, 2025; AppGAIL) | Search snippets describe GAIL for TMA approach decisions with a PPO generator and a cylindrical-grid state. No open copy and no arXiv record found; authors and volume not checked |
| Nigam, Choi, Parikh, Li & Tran, "Survey of Inverse Reinforcement Learning in Aviation and Future Outlooks", *JAIS* 23(4), 2026 | AIAA paywall (see `../controller_instruction_learning/README.md` §4) |
| Kazemnejad et al., VinePPO (arXiv 2410.01679) | Already listed in `../credit_assignment/download.sh` |
