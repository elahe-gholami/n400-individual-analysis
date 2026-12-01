#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np

from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE5A_REFERENCE = REPO_ROOT / 'provenance' / 'reference' / 'n400_stage5a' / 'n400_unified_stage5a'
sys.path.insert(0, str(STAGE5A_REFERENCE))

from stage5a_core import joint_permutation_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260801)
    n, k, c = 150, 15, 35
    y = np.tile([0, 1], n // 2).astype(np.int8)
    rng.shuffle(y)
    folds = np.repeat(np.arange(5), n // 5)
    target = (y == 1).astype(float)
    fixed = rng.normal(0, 0.4, n) - 1.4 * target
    candidates = rng.normal(0, 0.4, (n, 31))
    candidates[:, 13] -= 1.4 * target
    m2 = rng.normal(0, 0.4, (n, k, c)).astype(np.float32)
    topo = np.exp(-0.5 * (np.arange(c) / 6.0) ** 2)
    topo /= np.linalg.norm(topo)
    m2[:, 6, :] += (target * 2.5)[:, None] * topo[None, :]
    priors = np.vstack([
        np.roll(topo, shift) / np.linalg.norm(np.roll(topo, shift))
        for shift in [0, 3, 6, 9, 12, 15]
    ])
    temporal_meta = np.column_stack([
        np.repeat([320, 360, 400, 440, 480], 3),
        np.tile([45, 70, 100], 5)
    ]).astype(float)
    spatial_meta = [
        (center, width) for center in ["Cz", "CPz", "Pz"]
        for width in [0.5, 0.8]
    ]
    component = {"direction_multiplier": -1.0}
    results = joint_permutation_test(
        fixed, candidates, m2, y, folds, np.arange(275.0, 576.0, 10.0),
        component, {fold: np.eye(c) for fold in range(5)}, priors,
        {"M2-P100": [1.0]}, temporal_meta, spatial_meta, 99, rng
    )
    names = [result["model"] for result in results]
    technical = bool(
        names == ["M0", "M1", "M01", "M2-P100"]
        and all(np.isfinite(result[key]) for result in results for key in ["z", "effect", "se", "p"])
        and all(0 < result["p"] <= 0.05 for result in results)
        and results[-1]["population_lambda_median"] == 1.0
    )
    summary = {
        "spec_version": "1.0.0-n400-stage5a-unified-real",
        "models": names, "n_models": len(names), "n_permutations": 99,
        "all_detected_in_synthetic_signal": all(x["p"] <= 0.05 for x in results),
        "technical_status": "PASS" if technical else "FAIL",
        "important_note": "Synthetic smoke only; no real contrast was tested."
    }
    (args.output_dir / "stage5a_synthetic_smoke.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not technical:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
