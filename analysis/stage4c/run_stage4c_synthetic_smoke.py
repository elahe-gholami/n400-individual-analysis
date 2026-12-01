#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np

from stage4c_core import joint_permutation_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260731)
    n, k, c = 120, 15, 35
    y = np.tile([0, 1], n // 2).astype(np.int8)
    folds = np.repeat(np.arange(5), n // 5)
    rng.shuffle(y)
    m2 = rng.normal(0, 0.25, (n, k, c)).astype(np.float32)
    target = (y == 1).astype(float)
    topo = np.exp(-0.5 * (np.arange(c) / 5.0) ** 2)
    m2[:, 6, :] += 4.0 * target[:, None] * topo[None, :]
    fixed = rng.normal(0, 0.25, n) - 2.0 * target
    candidates = rng.normal(0, 0.25, (n, 31))
    candidates[:, 13] -= 2.0 * target
    centers = np.arange(275.0, 576.0, 10.0)
    priors = np.vstack([
        topo / np.linalg.norm(topo),
        np.roll(topo, 5) / np.linalg.norm(topo)
    ])
    temporal_meta = np.column_stack([
        np.repeat([320, 360, 400, 440, 480], 3),
        np.tile([45, 70, 100], 5)
    ])
    spatial_meta = [("CPz", 0.5), ("Pz", 0.8)]
    inv = {i: np.eye(c) for i in range(5)}
    variants = {
        "M2-P100": [1.0], "M2-P75": [0.75],
        "M2-P50": [0.5], "M2-ADAPT": [1.0, 0.75, 0.5]
    }
    component = {"direction_multiplier": -1.0}
    results = joint_permutation_test(
        fixed, candidates, m2, y, folds, centers, component, inv, priors,
        variants, temporal_meta, spatial_meta, 19, rng
    )
    finite = all(
        np.isfinite(x["z"]) and np.isfinite(x["effect"])
        and np.isfinite(x["se"]) and np.isfinite(x["p"])
        for x in results
    )
    names = [x["model"] for x in results]
    technical = bool(
        finite and len(results) == 7 and len(set(names)) == 7
        and all(0 < x["p"] <= 1 for x in results)
    )
    summary = {
        "spec_version": "0.8.0-m2-stage4c-calibrated-power",
        "n_models": len(results), "models": names,
        "all_finite": finite,
        "technical_status": "PASS" if technical else "FAIL",
        "important_note": "Synthetic technical smoke test only."
    }
    (args.output_dir / "stage4c_synthetic_smoke.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not technical:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
