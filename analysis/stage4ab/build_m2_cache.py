#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from m2_core import (
    extract_features, shrinkage_inverse_covariance, spatial_bank,
    temporal_bank, time_mask
)


def scalar_text(x):
    a = np.asarray(x).reshape(-1)
    return str(a[0]) if len(a) else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--crosswalk", required=True, type=Path)
    ap.add_argument("--fold-assignment", required=True, type=Path)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--spec", type=Path, default=Path(__file__).with_name("model_spec_m2.json"))
    args = ap.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    cw = pd.read_csv(args.crosswalk)
    fa = pd.read_csv(args.fold_assignment)
    eligible = cw[cw[spec["eligibility_column"]].astype(bool)].copy()
    eligible = eligible.merge(fa, on="item_group", how="left", validate="many_to_one")
    rows, issues = [], []

    for path in sorted(args.input_dir.glob("*_epochs.npz")):
        with np.load(path, allow_pickle=False) as z:
            subject, task = scalar_text(z["subject"]), scalar_text(z["task"])
            y_all, times = z["y"].astype(np.int8), z["times_ms"].astype(float)
            channels_all = z["channels"].astype(str)
            xyz_all = z["channel_xyz_m"].astype(float)
            epochs_all = z["epochs"]
            sub = eligible[
                (eligible.subject == subject) & (eligible.task == task)
            ].sort_values("npz_trial_index_0based")
            ix = sub.npz_trial_index_0based.to_numpy(dtype=int)
            folds = sub[spec["fold_column"]].to_numpy(dtype=int)
            y = y_all[ix]
            if not np.array_equal(y, sub.npz_y.to_numpy(dtype=np.int8)):
                raise ValueError(f"Crosswalk mismatch: {subject} {task}")
            lookup = {c: i for i, c in enumerate(channels_all)}
            channels = [c for c in spec["channels"] if c in lookup]
            missing = sorted(set(spec["channels"]) - set(channels))
            if len(channels) < spec["gates"]["minimum_selected_channels"]:
                raise ValueError(f"Too few M2 channels {subject} {task}: {len(channels)}")
            ci = [lookup[c] for c in channels]
            xyz = xyz_all[ci]
            epochs = np.asarray(epochs_all[ix][:, :, ci], dtype=np.float32)

        filters, temporal_meta = temporal_bank(times, spec["temporal_bank"])
        priors, spatial_meta = spatial_bank(channels, xyz, spec["spatial_bank"])
        features = extract_features(epochs, filters)
        baseline = time_mask(times, -200.0, 0.0)
        inv_covs = {}
        reg = spec["regularization"]
        for fold in sorted(np.unique(folds)):
            train = folds != fold
            samples = epochs[train][:, baseline, :].reshape(-1, len(channels))
            inv_covs[int(fold)] = shrinkage_inverse_covariance(
                samples, reg["covariance_diagonal_shrinkage"],
                reg["ridge_fraction_of_trace"]
            )
        inv_array = np.stack([inv_covs[i] for i in sorted(inv_covs)])
        out = args.cache_dir / f"{subject}_task-{task}_m2cache.npz"
        np.savez_compressed(
            out, subject=np.array([subject]), task=np.array([task]),
            y=y, folds=folds, features=features, channels=np.asarray(channels),
            xyz=xyz, priors=priors, temporal_meta=temporal_meta,
            spatial_center=np.asarray([x[0] for x in spatial_meta]),
            spatial_width=np.asarray([x[1] for x in spatial_meta], float),
            inverse_covariances=inv_array
        )
        rows.append({
            "subject": subject, "task": task, "n_trials": len(y),
            "n_channels": len(channels), "n_temporal_templates": len(filters),
            "n_spatial_priors": len(priors), "n_folds": len(np.unique(folds)),
            "missing_requested_channels": "|".join(missing),
            "cache_file": str(out), "status": "PASS"
        })
        print(f"cached {subject} {task}", flush=True)

    audit = pd.DataFrame(rows)
    audit.to_csv(args.cache_dir / "m2_cache_audit.csv", index=False)
    status = bool(
        len(audit) == spec["gates"]["required_units"]
        and (audit.n_folds == spec["gates"]["required_folds_per_unit"]).all()
        and (audit.status == "PASS").all()
    )
    summary = {
        "spec_version": spec["spec_version"], "n_units": len(audit),
        "total_trials": int(audit.n_trials.sum()) if len(audit) else 0,
        "minimum_channels": int(audit.n_channels.min()) if len(audit) else 0,
        "technical_status": "PASS" if status else "FAIL",
        "important_note": "Cache construction did not compute a real condition effect."
    }
    (args.cache_dir / "m2_cache_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not status:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
