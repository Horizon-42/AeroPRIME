"""Build the prior's configurations A–E with the current code and count their parameters (CPU, no data).

Usage (from the repository root, in the thesis env: ``conda activate aeroviz``):
``python docs/paper_materials/ablation/scripts/prior_configurations.py``.
Output: ``docs/paper_materials/ablation/measured/prior_configurations.json``. The names go by the width, then the depth
(prior §5): C and E are B21's runs, A is B5's 128-wide run (named B there), B and D are C with 2 and 8 layers. The
counts of C and E must equal the ones B21 recorded, or the script stops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import import_roots  # noqa: E402

import_roots.install()
from ts_transformer.prior.model import Prior, PriorConfig  # noqa: E402

PRIOR = ROOT / "4dTrajectory" / "outputs" / "POOLED" / "prior"
RUNS = {"A": "prior_base_20261006/B_full_s1337/KMSY", "C": "prior_b21_20261014/C_full_s1337/KMSY",
        "E": "prior_b21_20261014/E_full_s1337/KMSY"}
#: B and D: C with another depth
DEPTHS = {"B": 2, "D": 8}
OUT = Path(__file__).resolve().parents[1] / "measured" / "prior_configurations.json"

final = json.loads((PRIOR / "prior_b21_20261014" / "C_full_s1337" / "KMSY" / "config.json").read_text())["model_config"]
recorded = json.loads((PRIOR / "prior_b21_20261014" / "choice_configuration.json").read_text())["arms"]
out = {}
shapes = {}
for name, run in RUNS.items():
    config = json.loads((PRIOR / run / "config.json").read_text())
    shapes[name] = (run, {k: config["model_config"][k] for k in ("d_model", "layers", "heads", "feedforward", "dropout",
                                                                 "rope_base")}, config["train_config"])
for name, layers in DEPTHS.items():
    run, shape, train = shapes["C"]
    shapes[name] = (f"{run} with {layers} layers", {**shape, "layers": layers}, train)
for name in sorted(shapes):
    run, shape, train = shapes[name]
    parameters = sum(p.numel() for p in Prior(PriorConfig.from_dict({**final, **shape})).parameters())
    if name in ("C", "E") and parameters != recorded[f"{name}_full_s1337"]["parameters"]:
        raise SystemExit(f"{name}: {parameters} parameters, the cross-validation recorded "
                         f"{recorded[f'{name}_full_s1337']['parameters']}")
    out[name] = {"run": run, "model": shape, "train": train, "parameters_final_design": parameters}
OUT.write_text(json.dumps(out, indent=1) + "\n")
print(f"wrote {OUT.relative_to(ROOT)}")
