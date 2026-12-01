#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stage4c_core import (
    benchmark_feature_matrix, channel_distance_degrees, injection_topography,
    joint_permutation_test, permute_within_folds, temporal_bank
)


def load_units(m2_dir, benchmark_dir, spec):
    units = []
    for m2_path in sorted(m2_dir.glob("*_m2cache.npz")):
        with np.load(m2_path, allow_pickle=False) as z:
            subject, task = str(z["subject"][0]), str(z["task"][0])
            spatial_meta = list(zip(
                z["spatial_center"].astype(str),
                z["spatial_width"].astype(float)
            ))
            unit = {
                "subject": subject, "task": task,
                "y": z["y"].astype(np.int8), "folds": z["folds"].astype(int),
                "m2_features": z["features"].astype(np.float32),
                "channels": z["channels"].astype(str),
                "xyz": z["xyz"].astype(float), "priors": z["priors"].astype(float),
                "temporal_meta": z["temporal_meta"].astype(float),
                "spatial_meta": spatial_meta,
                "inv_covs": {
                    i: value for i, value in enumerate(
                        z["inverse_covariances"].astype(float)
                    )
                }
            }
        bpath = benchmark_dir / f"{subject}_task-{task}_benchmark.npz"
        if not bpath.exists():
            raise FileNotFoundError(f"Benchmark cache missing: {bpath}")
        with np.load(bpath, allow_pickle=False) as b:
            if not np.array_equal(unit["y"], b["y"].astype(np.int8)):
                raise ValueError(f"Benchmark label mismatch: {subject} {task}")
            if not np.array_equal(unit["folds"], b["folds"].astype(int)):
                raise ValueError(f"Benchmark fold mismatch: {subject} {task}")
            unit.update({
                "times": b["times_ms"].astype(float),
                "m0_fixed": b["m0_fixed"].astype(float),
                "m1_candidates": b["m1_candidates"].astype(float),
                "m1_centers": b["m1_centers"].astype(float)
            })
        filters, meta = temporal_bank(unit["times"], spec["temporal_bank"])
        if not np.allclose(meta, unit["temporal_meta"]):
            raise ValueError(f"Temporal-bank mismatch: {subject} {task}")
        unit["temporal_filters"] = filters
        units.append(unit)
    return units


def negative_gaussian(times, trial_centers, sigma):
    return -np.exp(
        -0.5 * (
            (np.asarray(times)[None, :] - np.asarray(trial_centers)[:, None])
            / float(sigma)
        ) ** 2
    )


def atomic_csv(frame, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def select_scenarios(spec, requested):
    all_scenarios = spec["injection_scenarios"]
    if not requested:
        return all_scenarios
    wanted = [x.strip() for x in requested.split(",") if x.strip()]
    lookup = {x["id"]: x for x in all_scenarios}
    missing = sorted(set(wanted) - set(lookup))
    if missing:
        raise SystemExit(f"Unknown scenario ids: {missing}")
    return [lookup[x] for x in wanted]


def ensure_run_config(path, config):
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != config:
            raise SystemExit(
                "Output directory contains a different Stage 4C run. "
                "Use another output directory."
            )
    else:
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m2-cache-dir", required=True, type=Path)
    ap.add_argument("--benchmark-cache-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument(
        "--spec", type=Path,
        default=Path(__file__).with_name("model_spec_m2_stage4c.json")
    )
    ap.add_argument("--scenario-ids", default=None)
    ap.add_argument("--outer-repetitions", type=int, default=None)
    ap.add_argument("--inner-permutations", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    scenarios = select_scenarios(spec, args.scenario_ids)
    outer_n = (
        args.outer_repetitions
        or spec["calibration"]["outer_repetitions_default"]
    )
    inner_n = (
        args.inner_permutations
        or spec["calibration"]["inner_permutations_default"]
    )
    seed = spec["seed"] if args.seed is None else args.seed
    if outer_n < 2 or inner_n < 19:
        raise SystemExit("Need outer repetitions >=2 and inner permutations >=19")
    if len(spec["injection_scenarios"]) != spec["gates"]["expected_scenarios"]:
        raise SystemExit("Specification scenario count mismatch")
    if len(spec["m2_variants"]) + 3 != spec["gates"]["expected_models"]:
        raise SystemExit("Specification model count mismatch")

    run_config = {
        "spec_version": spec["spec_version"], "seed": seed,
        "scenario_ids": [x["id"] for x in scenarios],
        "outer_repetitions": outer_n, "inner_permutations": inner_n
    }
    ensure_run_config(args.output_dir / "stage4c_run_config.json", run_config)
    units = load_units(
        args.m2_cache_dir, args.benchmark_cache_dir, spec
    )
    if len(units) != spec["gates"]["required_units"]:
        raise SystemExit(f"Expected 42 units, found {len(units)}")

    checkpoint = args.output_dir / "stage4c_checkpoint.csv"
    if checkpoint.exists():
        old = pd.read_csv(checkpoint)
        records = old.to_dict("records")
        done = set(zip(
            old.scenario_id.astype(str), old.outer_repetition.astype(int)
        ))
        print(f"resuming after {len(done)} completed steps", flush=True)
    else:
        records, done = [], set()

    alpha = float(spec["calibration"]["one_sided_alpha"])
    variant_lambdas = {
        name: [float(x) for x in values]
        for name, values in spec["m2_variants"].items()
    }
    scenario_index = {
        x["id"]: i for i, x in enumerate(spec["injection_scenarios"])
    }
    start = time.time()
    total = len(scenarios) * outer_n
    newly_done = 0

    for scenario in scenarios:
        sid = scenario["id"]
        sindex = scenario_index[sid]
        for outer in range(outer_n):
            key = (sid, outer)
            if key in done:
                continue
            rows = []
            for unit_index, unit in enumerate(units):
                ss = np.random.SeedSequence([seed, sindex, outer, unit_index])
                outer_rng, jitter_rng, inner_rng = [
                    np.random.default_rng(x) for x in ss.spawn(3)
                ]
                y_null = permute_within_folds(
                    unit["y"], unit["folds"], outer_rng
                )
                center = float(scenario["center_ms"])
                jitter = float(scenario["jitter_sd_ms"])
                trial_centers = (
                    np.full(len(y_null), center, dtype=float)
                    if jitter == 0 else
                    jitter_rng.normal(center, jitter, len(y_null))
                )
                wave = negative_gaussian(
                    unit["times"], trial_centers, scenario["sigma_ms"]
                )
                topo = injection_topography(
                    unit["channels"], unit["xyz"],
                    scenario["spatial_center"],
                    scenario["spatial_width_radians"]
                )
                target = (y_null == 1).astype(float)
                amplitude = float(scenario["amplitude_uv"])

                temporal_response = wave @ unit["temporal_filters"].T
                m2_features = (
                    unit["m2_features"]
                    + amplitude
                    * target[:, None, None]
                    * temporal_response[:, :, None]
                    * topo[None, None, :]
                )

                roi_ix = [
                    list(unit["channels"]).index(c)
                    for c in spec["component"]["roi_channels"]
                ]
                roi_gain = float(topo[roi_ix].mean())
                inj0, inj1, centers_check = benchmark_feature_matrix(
                    wave, unit["times"], spec["component"]
                )
                if not np.allclose(centers_check, unit["m1_centers"]):
                    raise ValueError(
                        f"M1 center mismatch: {unit['subject']} {unit['task']}"
                    )
                fixed = (
                    unit["m0_fixed"]
                    + amplitude * target * inj0 * roi_gain
                )
                candidates = (
                    unit["m1_candidates"]
                    + amplitude * target[:, None] * inj1 * roi_gain
                )

                results = joint_permutation_test(
                    fixed, candidates, m2_features, y_null, unit["folds"],
                    unit["m1_centers"], spec["component"], unit["inv_covs"],
                    unit["priors"], variant_lambdas, unit["temporal_meta"],
                    unit["spatial_meta"], inner_n, inner_rng
                )
                for result in results:
                    selected_center = result.get("spatial_center_mode", None)
                    spatial_error = (
                        channel_distance_degrees(
                            unit["channels"], unit["xyz"],
                            selected_center, scenario["spatial_center"]
                        )
                        if selected_center is not None else np.nan
                    )
                    latency = result.get("latency_median_ms", np.nan)
                    rows.append({
                        "scenario_id": sid, "scenario_family": scenario["family"],
                        "amplitude_peak_uv": amplitude,
                        "true_center_ms": center,
                        "injection_sigma_ms": float(scenario["sigma_ms"]),
                        "jitter_sd_ms": jitter,
                        "injection_spatial_center": scenario["spatial_center"],
                        "injection_spatial_width": float(
                            scenario["spatial_width_radians"]
                        ),
                        "outer_repetition": outer,
                        "subject": unit["subject"], "task": unit["task"],
                        "model": result["model"],
                        "inner_permutations": inner_n,
                        "z_observed": result["z"],
                        "effect_value": result["effect"],
                        "se_value": result["se"],
                        "permutation_p": result["p"],
                        "detected_alpha_0_05": result["p"] <= alpha,
                        "omnibus_driver": result.get("driver", ""),
                        "latency_median_ms": latency,
                        "latency_iqr_ms": result.get(
                            "latency_iqr_ms", np.nan
                        ),
                        "latency_abs_error_ms": (
                            abs(float(latency) - center)
                            if np.isfinite(latency) else np.nan
                        ),
                        "sigma_median_ms": result.get(
                            "sigma_median_ms", np.nan
                        ),
                        "selected_spatial_center": (
                            selected_center if selected_center is not None else ""
                        ),
                        "selected_spatial_width": result.get(
                            "spatial_width_median", np.nan
                        ),
                        "spatial_center_error_deg": spatial_error,
                        "population_lambda_median": result.get(
                            "population_lambda_median", np.nan
                        ),
                        "roi_injection_gain": roi_gain
                    })
            records.extend(rows)
            atomic_csv(pd.DataFrame(records), checkpoint)
            newly_done += 1
            print(
                f"completed {len(done) + newly_done}/{total}: "
                f"scenario={sid}, outer={outer + 1}/{outer_n}",
                flush=True
            )

    raw = pd.DataFrame(records)
    raw = raw[
        raw.scenario_id.isin([x["id"] for x in scenarios])
        & (raw.outer_repetition < outer_n)
    ].copy()
    raw.to_csv(args.output_dir / "stage4c_power_raw.csv.gz", index=False)

    group = [
        "task", "scenario_id", "scenario_family", "amplitude_peak_uv",
        "jitter_sd_ms", "injection_spatial_center",
        "injection_spatial_width", "model"
    ]
    summary = raw.groupby(group, dropna=False).agg(
        n_tests=("detected_alpha_0_05", "size"),
        calibrated_power=("detected_alpha_0_05", "mean"),
        mean_permutation_p=("permutation_p", "mean"),
        mean_z=("z_observed", "mean"),
        mean_effect_value=("effect_value", "mean"),
        mean_latency_abs_error_ms=("latency_abs_error_ms", "mean"),
        mean_latency_iqr_ms=("latency_iqr_ms", "mean"),
        mean_spatial_center_error_deg=("spatial_center_error_deg", "mean"),
        mean_population_lambda=("population_lambda_median", "mean"),
        mean_roi_injection_gain=("roi_injection_gain", "mean")
    ).reset_index()
    summary.to_csv(
        args.output_dir / "stage4c_power_summary.csv", index=False
    )

    null_summary = summary[summary.scenario_family == "null"].copy()
    if len(null_summary):
        low, high = spec["calibration"]["null_false_positive_descriptive_band"]
        null_summary = null_summary.rename(
            columns={"calibrated_power": "false_positive_rate"}
        )
        null_summary["inside_descriptive_band"] = (
            null_summary.false_positive_rate.between(low, high)
        )
        null_status = (
            "PASS" if null_summary.inside_descriptive_band.all() else "REVIEW"
        )
    else:
        null_summary["inside_descriptive_band"] = pd.Series(dtype=bool)
        null_status = "NOT_RUN"
    null_summary.to_csv(
        args.output_dir / "stage4c_null_summary.csv", index=False
    )

    power_wide = summary.pivot_table(
        index=[
            "task", "scenario_id", "scenario_family", "amplitude_peak_uv",
            "jitter_sd_ms", "injection_spatial_center",
            "injection_spatial_width"
        ],
        columns="model", values="calibrated_power", aggfunc="first"
    ).reset_index()
    for model in variant_lambdas:
        power_wide[f"{model}_minus_M01"] = (
            power_wide[model] - power_wide["M01"]
        )
    power_wide.to_csv(
        args.output_dir / "stage4c_model_comparison.csv", index=False
    )

    recovery = summary[
        summary.model.isin(["M1"] + list(variant_lambdas))
    ].copy()
    recovery.to_csv(
        args.output_dir / "stage4c_recovery_summary.csv", index=False
    )

    expected = (
        len(scenarios) * outer_n * len(units)
        * spec["gates"]["expected_models"]
    )
    technical = bool(
        len(raw) == expected
        and not raw.duplicated(
            ["scenario_id", "outer_repetition", "subject", "task", "model"]
        ).any()
        and np.isfinite(
            raw[["z_observed", "effect_value", "se_value", "permutation_p"]]
        ).all().all()
        and raw.permutation_p.between(0, 1).all()
    )
    run_summary = {
        "spec_version": spec["spec_version"], "seed": seed,
        "outer_repetitions": outer_n, "inner_permutations": inner_n,
        "n_units": len(units), "n_scenarios": len(scenarios),
        "n_models": spec["gates"]["expected_models"],
        "n_rows": len(raw),
        "technical_status": "PASS" if technical else "FAIL",
        "null_calibration_status": null_status,
        "elapsed_seconds_this_invocation": time.time() - start,
        "important_note": (
            "Stage 4C estimates calibrated injection power and recovery. "
            "It does not test the original real condition contrast."
        )
    }
    (args.output_dir / "stage4c_run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_summary, indent=2))
    if not technical:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
