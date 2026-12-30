# Physics-informed trajectory prediction and generation — six sources (three added 2026-10-22, two 2026-10-23, one 2026-10-27)

**Question.** Is physics-informed trajectory prediction a thin field, or was the reading list incomplete? A search
of OpenAlex (2019–2026, title/abstract: physics-informed / physics-guided + aircraft / flight / vessel / UAV
trajectory) on 2026-10-22 found few aircraft-trajectory papers and most of the rest in adjacent domains. These
were added to `../../literature_review/related_work_reading_list.md` §5 (rows 49a–49c on 2026-10-22; 49d–49e on 2026-10-23
after the question "has a full PINN been applied to trajectory prediction?"). The older
physics-informed aviation papers are in `../control_normalization/papers/`.
**Reading depth: abstract and first page only. No paper here was read in full** (49d: the loss-function section was read as well).

| file (`papers/`) | citation | what it does | notes |
|---|---|---|---|
| `FlightGen_Zhang2026_…pdf` | A. Zhang, M. Li, D. Yao, Y. Lin, Z. Fan, M. Lei, Y. Liu, S. Ma, J. Bi, *KDD 2026*, pp. 6421–6432, DOI 10.1145/3770855.3817965 | Generates flight trajectories controlled by a given airway. Two-stage diffusion; the abstract says it keeps speed, acceleration and climb-rate constraints. Two real ADS-B datasets. | Generation, not prediction. The abstract does not say whether it covers approach. 12 pages. Source code on Zenodo (DOI in the paper). **Not fetchable by `download.sh`** (ACM blocks curl); saved from a browser. |
| `UAVPhysicsResidual_Islam2026_…pdf` | M. A. Islam, S. Förster, T. Zhang, H. Fricke, *Scientific Reports* 16(1), 2026, DOI 10.1038/s41598-026-67222-5 | Physics-based model plus a learned residual correction, per flight phase. | Urban UAVs, not crewed aircraft. 35 pages. |
| `VesselPINN_Alam2025_…pdf` | M. M. Alam, A. Soares, J. F. Rodrigues-Jr., G. Spadon, *19th Int. Symposium on Spatial and Temporal Data (SSTD)*, 2025; arXiv:2506.12029 | Writes first- and second-order finite-difference kinematics into the training loss of a vessel-track predictor. | Vessels, not aircraft. The venue is the arXiv `journal_ref`; the PDF is the **arXiv version**, not the ACM one (DOI 10.1145/3748777.3748779). 10 pages. |
| `UAMPINN_InbarajChen2026_…pdf` | A. Inbaraj, J. Chen, *J. Aerospace Information Systems* 23(4):337–345, 2026, DOI 10.2514/1.I011720 | The closest full PINN here: autodiff derivatives of the network output are compared with 6-DoF equations-of-motion accelerations (residual loss, eq. 9); ensemble and NLL for uncertainty. | eVTOL, NASA GUAM **simulation** data, not real flights. 9 pages. The PDF is the author's copy from the SDSU site (it carries an AIAA download stamp). |
| `NODEFDM_Jarry2025_…pdf` | G. Jarry, R. Dalmau, X. Olive, P. Very, arXiv:2509.23307, 2025 | Neural ODE flight-dynamics model for the A320 on QAR data: analytical kinematics + regressed propulsion and angle models + neural ODE. Altitude and speed only. | Physics in the model structure, not a residual loss (no "residual" in the text). arXiv only. 8 pages. |
| `PRIME_Song2022_…pdf` | H. Song, D. Luan, W. Ding, M. Y. Wang, Q. Chen, *CoRL 2021*, PMLR 164:1035–1045, 2022; arXiv:2103.04027 | PRIME (Prediction with Model-based Planning): a model-based generator produces vehicle trajectories under explicit constraints, so every candidate is feasible; a learned evaluator scores and selects among them for multimodal prediction. Argoverse. | On-road vehicles, not aircraft. Feasibility by construction (generator + evaluator), not by a loss. Added 2026-10-27 after a name-clash check (the thesis framework had been called PRIME). 11 pages. |

**PINN foundations** (added 2026-11-13, moved from the untracked root folder `models/PINN/`; not in `download.sh`):

| file (`papers/`) | citation |
|---|---|
| `Physics Informed Deep Learning (Part I)- Data-driven Solutions of Nonlinear Partial Di erential Equations.pdf` | M. Raissi, P. Perdikaris, G. E. Karniadakis, arXiv:1711.10561, 2017 (the original PINN) |
| `AN EXPERT’S GUIDE TO TRAINING PHYSICS-INFORMED NEURAL NETWORKS.pdf` | S. Wang, S. Sankaran, H. Wang, P. Perdikaris, arXiv:2308.08468, 2023 |
| `A hands-on introduction to Physics-Informed Neural Networks for solving partial differential equations with benchmark tests taken from astrophysics and plasma physics.pdf` | H. Baty (Université de Strasbourg), arXiv:2403.00599, 2024 |

PDFs are not tracked in git. `./download.sh` re-fetches the five that curl can reach.
