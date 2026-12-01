#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from m2_core import m2_permutation_test, permute_within_folds


def load_cache(path):
    with np.load(path, allow_pickle=False) as z:
        spatial_meta = list(zip(z["spatial_center"].astype(str), z["spatial_width"].astype(float)))
        return {
            "subject": str(z["subject"][0]), "task": str(z["task"][0]),
            "y": z["y"], "folds": z["folds"], "features": z["features"],
            "inv_covs": {i: x for i, x in enumerate(z["inverse_covariances"])},
            "priors": z["priors"], "temporal_meta": z["temporal_meta"],
            "spatial_meta": spatial_meta
        }


def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--spec", type=Path, default=Path(__file__).with_name("model_spec_m2.json"))
    ap.add_argument("--outer-repetitions", type=int, default=None)
    ap.add_argument("--inner-permutations", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    outer_n = args.outer_repetitions or spec["calibration"]["outer_repetitions_default"]
    inner_n = args.inner_permutations or spec["calibration"]["inner_permutations_default"]
    seed = spec["seed"] if args.seed is None else args.seed
    files = sorted(args.cache_dir.glob("*_m2cache.npz"))
    if len(files) != spec["gates"]["required_units"]:
        raise SystemExit(f"Expected 42 cache files, found {len(files)}")

    checkpoint = args.output_dir / "m2_null_checkpoint.csv"
    if checkpoint.exists():
        old = pd.read_csv(checkpoint)
        records, done = old.to_dict("records"), set(old.outer_repetition.astype(int))
        print(f"resuming after {len(done)} outer repetitions", flush=True)
    else:
        records, done = [], set()
    alpha = spec["calibration"]["one_sided_alpha"]
    lambdas = spec["spatial_bank"]["individual_template_lambdas"]
    start = time.time()

    caches = [load_cache(p) for p in files]
    for outer in range(outer_n):
        if outer in done:
            continue
        rows = []
        for unit_index, unit in enumerate(caches):
            ss = np.random.SeedSequence([seed, outer, unit_index])
            outer_rng, inner_rng = [np.random.default_rng(x) for x in ss.spawn(2)]
            y_null = permute_within_folds(unit["y"], unit["folds"], outer_rng)
            result = m2_permutation_test(
                unit["features"], y_null, unit["folds"], unit["inv_covs"],
                unit["priors"], lambdas, unit["temporal_meta"],
                unit["spatial_meta"], inner_n, inner_rng
            )
            selected = result["selected_rows"]
            rows.append({
                "outer_repetition": outer, "subject": unit["subject"],
                "task": unit["task"], "model": "M2",
                "inner_permutations": inner_n, "z_observed": result["z"],
                "effect_score": result["effect"], "se_score": result["se"],
                "permutation_p": result["permutation_p"],
                "detected_alpha_0_05": result["permutation_p"] <= alpha,
                "center_median_ms": result["center_median_ms"],
                "center_iqr_ms": result["center_iqr_ms"],
                "median_population_lambda": float(np.median(
                    [x["population_lambda"] for x in selected]
                ))
            })
        records.extend(rows)
        atomic_csv(pd.DataFrame(records), checkpoint)
        print(f"completed outer repetition {outer + 1}/{outer_n}", flush=True)

    raw = pd.DataFrame(records)
    raw = raw[raw.outer_repetition < outer_n].copy()
    raw.to_csv(args.output_dir / "m2_null_raw.csv.gz", index=False)
    summary = raw.groupby("task").agg(
        n_tests=("detected_alpha_0_05", "size"),
        false_positive_rate=("detected_alpha_0_05", "mean"),
        mean_permutation_p=("permutation_p", "mean"),
        mean_center_ms=("center_median_ms", "mean"),
        mean_center_iqr_ms=("center_iqr_ms", "mean"),
        mean_population_lambda=("median_population_lambda", "mean")
    ).reset_index()
    low, high = spec["calibration"]["null_false_positive_descriptive_band"]
    summary["inside_descriptive_band"] = summary.false_positive_rate.between(low, high)
    summary.to_csv(args.output_dir / "m2_null_summary.csv", index=False)
    technical = bool(
        len(raw) == outer_n * len(files)
        and not raw.duplicated(["outer_repetition", "subject", "task"]).any()
        and np.isfinite(
            raw[["z_observed", "effect_score", "se_score", "permutation_p"]]
        ).all().all()
    )
    calibration_pass = bool(summary.inside_descriptive_band.all())
    run = {
        "spec_version": spec["spec_version"], "seed": seed,
        "outer_repetitions": outer_n, "inner_permutations": inner_n,
        "n_units": len(files), "n_rows": len(raw),
        "technical_status": "PASS" if technical else "FAIL",
        "m2_null_calibration_status": "PASS" if calibration_pass else "REVIEW",
        "elapsed_seconds_this_invocation": time.time() - start
    }
    (args.output_dir / "m2_null_run_summary.json").write_text(
        json.dumps(run, indent=2), encoding="utf-8"
    )
    print(json.dumps(run, indent=2))
    if not technical:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
