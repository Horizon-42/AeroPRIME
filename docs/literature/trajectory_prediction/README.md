# Trajectory prediction — papers collected by hand (organised 2026-10-19)

These PDFs were moved here from `4dTrajectory/docs/` and `docs/optimization/traditional/`. They were
collected by hand earlier, so **there is no `download.sh`** (the source URLs were not recorded; the DOIs the
papers print are given below). The PDFs are not tracked in git (root `.gitignore` has `*.pdf`).
**Reading depth: the first page only** (title, authors, venue, abstract). Nothing here was read in full, and
the "kind" column is a label from the title and abstract, not a judgement of the method.

Two copies from the move were deleted because they are byte-identical to files already in sibling folders
(checked by MD5): Xiang & Chen 2024 (`../prediction_horizons/papers/XiangChen2024_…pdf`) and Zhang et al.,
*Nature Communications* 2023, time-frequency wavelet transform
(`../hierarchical_prediction/papers/WTFTP_Guo2023_…pdf`).

Seven more came on 2026-11-13 from the untracked root folder `runway_schedule/arrival_sequencing_scheduling/`
(the seven rows from Yoon & Lee to Verdonk Gallego in the first table). Three of its files were the same papers as files already here and were not
kept: Yoon & Lee's multi-agent inverted transformer (a second download of
`../procedure_hard_constraints/papers/yoon2025_multiagent_itransformer_tp.pdf`), FlightBERT++ (the 8-page AAAI-24
version; the extended arXiv v4 is `../hierarchical_prediction/papers/FlightBERTpp_Guo2023_…pdf`), and Kong et al.'s
hard-landing paper, whose final paginated version (T-ITS 23(10)) replaced the early-access copy under the same name.

Also here: `classic_methods_reading_list.md` (Chinese table of the best paper per method class: physics,
intent, filtering, procedure, optimisation; moved from `docs/optimization/traditional/reading_list.md`) and the
Chinese survey `papers/面向终端空域的四维飞机轨迹预测_近五年高质量期刊AI方法深度调研报告.{pdf,md}`
(14 pages; the author and date are not printed on the first page, so treat its claims as unverified).

## Data-driven prediction

| file (`papers/`) | citation | kind |
|---|---|---|
| `prob_air_traj_models.pdf` | S. T. Barratt, M. J. Kochenderfer, S. P. Boyd, "Learning Probabilistic Trajectory Models of Aircraft in Terminal Airspace from Position Data", *IEEE T-ITS*, DOI 10.1109/TITS.2018.2877572 (arXiv 1810.09568) | probabilistic generative, terminal area |
| `4-D_Flight_Trajectory_Prediction_With_Constrained_LSTM_Network.pdf` | Z. Shi, M. Xu, Q. Pan, "4-D Flight Trajectory Prediction With Constrained LSTM Network", *IEEE T-ITS* 22(11), 2021, DOI 10.1109/TITS.2020.3004807 | LSTM with constraints |
| `Hybrid_Machine_Learning_and_Estimation-Based_Flight_Trajectory_Prediction_in_Terminal_Airspace.pdf` | H.-C. Choi, C. Deng, I. Hwang, "Hybrid Machine Learning and Estimation-Based Flight Trajectory Prediction in Terminal Airspace", *IEEE Access* 2021, DOI 10.1109/ACCESS.2021.3126117 | ML + estimation, terminal area |
| `4D-flight-trajectory-ATL.pdf` | H. Shafienya, A. C. Regan, "4D flight trajectory prediction using a hybrid Deep Learning prediction method based on ADS-B technology: A case study of Atlanta (ATL)", *Transportation Research Part C* 144, 2022, 103878 | hybrid deep learning, ADS-B |
| `long_term-4d-Trajectory-GA.pdf` | X. Wu, H. Yang, H. Chen, Q. Hu, H. Hu, "Long-term 4D trajectory prediction using generative adversarial networks", *Transportation Research Part C* 136, 2022, 103554 | GAN |
| `Data-driven_trajectory_prediction_with_weather_uncertainties.pdf` | Y. Pang, X. Zhao, H. Yan, Y. Liu, "Data-driven trajectory prediction with weather uncertainties: A Bayesian deep learning approach", *Transportation Research Part C* 130, 2021, 103326 | Bayesian deep learning, weather |
| `zhang-liu-2024-four-dimensional-aircraft-trajectory-prediction-based-on-generative-deep-learning.pdf` | H. Zhang, Z. Liu, "Four-Dimensional Aircraft Trajectory Prediction Based on Generative Deep Learning", *J. Aerospace Information Systems* 21(7), 2024, DOI 10.2514/1.I011333 | generative deep learning |
| `A_Sector-specific_probabilistic_approach_for_4D_aircraft_trajectory_generation.pdf` | N. Pepper, G. De Ath, B. Carvell, A. Hodgkin, T. Dodwell, M. Thomas, R. Everson, "A sector-specific probabilistic approach for 4D aircraft trajectory generation", *Transportation Research Part C* 179, 2025, 105291 | probabilistic generation, en route |
| `4D trajectory prediction and conflict detection in terminal areas based on an improved convolutional network.pdf` | X. Ma, L. Zheng, X. Lu, "4D trajectory prediction and conflict detection in terminal areas based on an improved convolutional network", *PLOS ONE*, 14 Feb 2025, DOI 10.1371/journal.pone.0317549 | CNN, terminal area |
| `Automated_data-driven_prediction_on_aircraft_Estimated Time of Arrival.pdf` | Z. Wang, M. Liang, D. Delahaye, "Automated data-driven prediction on aircraft Estimated Time of Arrival", *J. Air Transport Management* 88, 2020, 101840 | arrival-time prediction |
| `Bayesian_Deep_Learning_for_Aircraft_Hard_Landing_Safety_Assessment.pdf` | Y. Kong, X. Zhang, S. Mahadevan, "Bayesian Deep Learning for Aircraft Hard Landing Safety Assessment", *IEEE T-ITS*, 2022, DOI 10.1109/TITS.2022.3162566 | landing-safety assessment, not trajectory prediction |
| `Aircraft_Trajectory_Prediction_with_Inverted_Trans.pdf` | S. Yoon, K. Lee, "Aircraft Trajectory Prediction with Inverted Transformer", *IEEE Access*, 2025, DOI 10.1109/ACCESS.2025.3539742 (author version) | iTransformer, single aircraft. The same authors' multi-agent version is `../procedure_hard_constraints/papers/yoon2025_multiagent_itransformer_tp.pdf` |
| `An_Inverted_Transformer_Framework_for_Aviation_Tra.pdf` | G. Lu, Y. Ou, W. Li, X. Zeng, Z. Zhang, D. Huang, I. Kotenko, "An Inverted Transformer Framework for Aviation Trajectory Prediction with Multi-Flight Mode Fusion", MDPI article, 2025 | iTransformer + flight-mode fusion |
| `Multi-route_aircraft_trajectory_prediction_using_T.pdf` | J. Silvestre, P. Mielgo, A. Bregon, M. A. Martínez-Prieto, P. C. Álvarez-Esteban, "Multi-route aircraft trajectory prediction using Temporal Fusion Transformers", *IEEE Access*, 2024, DOI 10.1109/ACCESS.2024.3415419 | Temporal Fusion Transformer |
| `Flight_Trajectory_Prediction.pdf` | F. Li, X. Xu, R. Wang, M. Ma, Z. Dong, "Flight Trajectory Prediction Based on Automatic Dependent Surveillance-Broadcast Data Fusion with Interacting Multiple Model and Informer Framework", MDPI article, 2025 | IMM + Informer |
| `TCN-Informer-Based_Flight_Trajectory_Prediction_fo.pdf` | Z. Dong, B. Fan, F. Li, X. Xu, H. Sun, W. Cao, "TCN-Informer-Based Flight Trajectory Prediction for Aircraft in the Approach Phase", *Sustainability*, 2023 | TCN + Informer, approach phase |
| `predicting_aircraft_trajectories_from_sparse_satellite.pdf` | R. Shan et al., "A deep learning framework for predicting aircraft trajectories from sparse satellite observations" (HiFormer), *Scientific Reports*, 2025, DOI 10.1038/s41598-025-27064-z | direct multi-step, sparse satellite ADS-B |
| `AirTrafficInterdependency_modelling_and_its application_to_Trajectory_Prediction.pdf` | C. E. Verdonk Gallego, M. A. Amaro Carmona, R. M. Arnaldo Valdés, F. J. Sáez Nieto, M. García Martínez (UPM), "A Machine Learning approach to Air Traffic Interdependency modelling and its application to Trajectory Prediction" (45 p.; venue not printed on page 1) | traffic interdependency |
| `descent-trajectory-modelling-for-the-landing-system-5c16i8k0m9.pdf` | H. Glaser-Opitz, J. Labun, K. Budajová, L. Glaser-Opitz, "Descent trajectory modelling for the landing system prototype", *Transport* 35(2):133–142, 2020, DOI 10.3846/transport.2020.12231 | descent modelling |

## Physics, procedure and survey

| file (`papers/`) | citation | kind |
|---|---|---|
| `Aircraft trajectory prediction and synchronization for air traffic management applications.pdf` | S. Mondoloni, N. Rozen, *Progress in Aerospace Sciences* 119, 2020, 100640 (43 p.) | survey |
| `Trajectory Prediction for Vectored Area Navigation Arrivals.pdf` | S. Hong, K. Lee, *J. Aerospace Information Systems*, DOI 10.2514/1.I010245 | procedure-based, terminal area |
| `Adaptive_improvement_of_aircraft_climb_performance_for_air_traffic_control_applications.pdf` | G. L. Slater, *Proc. 2002 IEEE International Symposium on Intelligent Control*, Vancouver | physics-based, climb |

## Dataset

| file (`papers/`) | citation | note |
|---|---|---|
| `Image, speech, and ADS-B trajectory datasets for terminal airspace operations.pdf` | J. Patrikar et al., TartanAviation, *Scientific Data* | The published version; the arXiv version is in `../controller_instruction_learning/papers/` |
