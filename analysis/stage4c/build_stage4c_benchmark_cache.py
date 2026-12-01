#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage4c_core import benchmark_feature_matrix


def scalar_text(x):
    a = np.asarray(x).reshape(-1)
    return str(a[0]) if len(a) else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--crosswalk", required=True, type=Path)
    ap.add_argument("--fold-assignment", required=True, type=Path)
    ap.add_argument("--m2-cache-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument(
        "--spec", type=Path,
        default=Path(__file__).with_name("model_spec_m2_stage4c.json")
    )
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    cw = pd.read_csv(args.crosswalk)
    fa = pd.read_csv(args.fold_assignment)
    eligible = cw[cw[spec["eligibility_column"]].astype(bool)].copy()
    eligible = eligible.merge(fa, on="item_group", how="left", validate="many_to_one")
    component = spec["component"]
    rows = []

    for path in sorted(args.input_dir.glob("*_epochs.npz")):
        with np.load(path, allow_pickle=False) as z:
            subject, task = scalar_text(z["subject"]), scalar_text(z["task"])
            y_all = z["y"].astype(np.int8)
            times = z["times_ms"].astype(float)
            channels = z["channels"].astype(str)
            sub = eligible[
                (eligible.subject == subject) & (eligible.task == task)
            ].sort_values("npz_trial_index_0based")
            ix = sub.npz_trial_index_0based.to_numpy(dtype=int)
            folds = sub[spec["fold_column"]].to_numpy(dtype=int)
            y = y_all[ix]
            if not np.array_equal(y, sub.npz_y.to_numpy(dtype=np.int8)):
                raise ValueError(f"Crosswalk mismatch: {subject} {task}")
            lookup = {c: i for i, c in enumerate(channels)}
            missing = sorted(set(component["roi_channels"]) - set(lookup))
            if missing:
                raise ValueError(
                    f"Missing benchmark ROI channels {subject} {task}: {missing}"
                )
            roi_ix = [lookup[c] for c in component["roi_channels"]]
            trace = np.asarray(
                z["epochs"][ix][:, :, roi_ix], dtype=np.float32
            ).mean(axis=2, dtype=np.float64)

        m2_path = args.m2_cache_dir / f"{subject}_task-{task}_m2cache.npz"
        if not m2_path.exists():
            raise FileNotFoundError(f"M2 cache missing: {m2_path}")
        with np.load(m2_path, allow_pickle=False) as m2:
            if not np.array_equal(y, m2["y"].astype(np.int8)):
                raise ValueError(f"M2 label mismatch: {subject} {task}")
            if not np.array_equal(folds, m2["folds"].astype(int)):
                raise ValueError(f"M2 fold mismatch: {subject} {task}")

        fixed, candidates, centers = benchmark_feature_matrix(
            trace, times, component
        )
        out = args.output_dir / f"{subject}_task-{task}_benchmark.npz"
        np.savez_compressed(
            out, subject=np.array([subject]), task=np.array([task]),
            y=y, folds=folds, times_ms=times,
            m0_fixed=np.asarray(fixed, dtype=np.float32),
            m1_candidates=np.asarray(candidates, dtype=np.float32),
            m1_centers=np.asarray(centers, dtype=float)
        )
        rows.append({
            "subject": subject, "task": task, "n_trials": len(y),
            "n_folds": len(np.unique(folds)),
            "n_m1_candidates": len(centers), "cache_file": str(out),
            "status": "PASS"
        })
        print(f"cached benchmark {subject} {task}", flush=True)

    audit = pd.DataFrame(rows)
    audit.to_csv(args.output_dir / "stage4c_benchmark_cache_audit.csv", index=False)
    technical = bool(
        len(audit) == spec["gates"]["required_units"]
        and (audit.n_folds == spec["gates"]["required_folds_per_unit"]).all()
        and (audit.status == "PASS").all()
    )
    summary = {
        "spec_version": spec["spec_version"],
        "n_units": len(audit),
        "total_trials": int(audit.n_trials.sum()) if len(audit) else 0,
        "technical_status": "PASS" if technical else "FAIL",
        "important_note": (
            "This cache contains M0/M1 noise features only and computes no "
            "real condition test."
        )
    }
    (args.output_dir / "stage4c_benchmark_cache_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not technical:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
