# Trajectory optimisation and optimisation background — papers collected by hand (organised 2026-10-19)

Moved here from `docs/optimization/traditional/` and `docs/optimization/`. Collected by hand, so **there is
no `download.sh`**. PDFs are not tracked in git. **Reading depth: the first page only.** These are the sources
for the optimisation baseline in `optimization/` (direct collocation + IPOPT).

| file (`papers/`) | citation | kind |
|---|---|---|
| `survey_of_numerical_methods_for_trajectory_optimization.pdf` | J. T. Betts, *J. Guidance, Control, and Dynamics* 21(2), 1998, DOI 10.2514/2.4231 | survey |
| `Direct Trajectory Optimization Using Nonlinear Programming and Collocation.pdf` | C. R. Hargraves, S. W. Paris, *J. Guidance* 10(4):338–342, 1987, DOI 10.2514/3.20223 | direct collocation (origin) |
| `An Introduction to TrajectoryOptimization-How to Do YourOwn Direct Collocation.pdf` | M. Kelly, *SIAM Review* 59(4):849–904, 2017 | tutorial |
| `Transcription Methods for Trajectory Optimization A beginners tutorial.pdf` | M. P. Kelly, arXiv 1707.00284, 2017 (14 p.) | tutorial |
| `A Multiple Shooting Algorithm for Direct Solution of Optimal Control Problems.pdf` | H. G. Bock, K. J. Plitt, 9th IFAC World Congress, Budapest, 1984 | multiple shooting |
| `Multiobjective_4D_Trajectory_Optimization_for_Integrated_Avionics_and_Air_Traffic_Management_Systems.pdf` | A. Gardi, R. Sabatini, T. Kistan, *IEEE Trans. Aerospace and Electronic Systems*, 2019 | 4-D trajectory optimisation, aviation |
| `bv_cvxbook.pdf` | S. Boyd, L. Vandenberghe, *Convex Optimization* (714 p.; the first page shows only the title) | textbook |
| `116-A-Gentle-Introduction-to-Optimization-B.-Guenin-J.-Könemann-L.-Tunçel-Edisi-1-2014.pdf` | B. Guenin, J. Könemann, L. Tunçel, *A Gentle Introduction to Optimization* (1st ed., 2014; 403 p.; the first page shows no text) | textbook |
| `Optimization Theory for Beginners.pdf` | No author or date on the first page (14 p.); source unknown | overview report |
| `The-Origin-of-Method-of-Steepest-Descent.pdf` | S. S. Petrova, A. D. Solov'ev, *Historia Mathematica* 24:361–375, 1997 | history |
| `Waypoint-Sequencing Model Predictive Control for Ship.pdf` | M. Marjanović, J. Prpić-Oršić, M. Valčić, "Waypoint-Sequencing Model Predictive Control for Ship Weather Routing Under Forecast Uncertainty", *J. Marine Science and Engineering* 14(2):118, 7 Jan 2026 | MPC example from the ship domain |

Not on disk although the earlier reading list names them: the IPOPT paper (Wächter & Biegler 2006) and the
CasADi paper (Andersson et al. 2019). They were not in `docs/optimization/traditional/` when this folder was made.
