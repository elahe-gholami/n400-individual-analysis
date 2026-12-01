#!/usr/bin/env python3
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE5A_REFERENCE = REPO_ROOT / 'provenance' / 'reference' / 'n400_stage5a' / 'n400_unified_stage5a'
sys.path.insert(0, str(STAGE5A_REFERENCE))

from stage5a_core import joint_permutation_test
from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE5A_REFERENCE = REPO_ROOT / 'provenance' / 'reference' / 'n400_stage5a' / 'n400_unified_stage5a'
sys.path.insert(0, str(STAGE5A_REFERENCE))

from stage5a_io import (
    atomic_csv, atomic_json, bh_adjust, binomial_greater, canonical_digest,
    manifest_frame, mcnemar_exact_two_sided, sha256_file, validate_inputs,
    verify_lock
)


def summarize(raw, lock):
    alpha = lock["permutation"]["one_sided_alpha"]
    raw = raw.copy()
    raw["bh_q_within_model_task"] = np.nan
    for (_, _), index in raw.groupby(["model", "task"]).groups.items():
        raw.loc[index, "bh_q_within_model_task"] = bh_adjust(
            raw.loc[index, "permutation_p"]
        )
    summaries = []
    for (task, model), group in raw.groupby(["task", "model"], sort=True):
        k, n = int(group.detected_alpha_0_05.sum()), int(len(group))
        summaries.append({
            "task": task, "model": model, "n_units": n, "n_detected": k,
            "detection_fraction": float(k / n),
            "exact_binomial_p_greater_than_0p05": binomial_greater(k, n, alpha),
            "median_permutation_p": float(group.permutation_p.median()),
            "n_bh_significant_within_model_task": int(
                (group.bh_q_within_model_task <= alpha).sum()
            ),
            "scope_note": "task-specific primary summary"
        })
    for model, group in raw.groupby("model", sort=True):
        summaries.append({
            "task": "All_descriptive_only", "model": model,
            "n_units": int(len(group)),
            "n_detected": int(group.detected_alpha_0_05.sum()),
            "detection_fraction": float(group.detected_alpha_0_05.mean()),
            "exact_binomial_p_greater_than_0p05": np.nan,
            "median_permutation_p": float(group.permutation_p.median()),
            "n_bh_significant_within_model_task": int(
                (group.bh_q_within_model_task <= alpha).sum()
            ),
            "scope_note": "descriptive; tasks overlap by participant"
        })
    return raw, pd.DataFrame(summaries)


def make_wide(raw):
    values = raw.pivot(
        index=["subject", "task"], columns="model",
        values=["permutation_p", "detected_alpha_0_05", "z_observed"]
    )
    values.columns = [f"{metric}__{model}" for metric, model in values.columns]
    return values.reset_index()


def pairwise_mcnemar(raw, lock):
    models = lock["models"]
    rows = []
    for task in ["N400Active", "N400Passive"]:
        wide = raw[raw.task == task].pivot(
            index="subject", columns="model", values="detected_alpha_0_05"
        ).astype(bool)
        for first, second in combinations(models, 2):
            both = int((wide[first] & wide[second]).sum())
            first_only = int((wide[first] & ~wide[second]).sum())
            second_only = int((~wide[first] & wide[second]).sum())
            neither = int((~wide[first] & ~wide[second]).sum())
            rows.append({
                "task": task, "model_a": first, "model_b": second,
                "n_paired_units": int(len(wide)), "both_detected": both,
                "model_a_only": first_only, "model_b_only": second_only,
                "neither_detected": neither,
                "detection_difference_b_minus_a": float(
                    wide[second].mean() - wide[first].mean()
                ),
                "mcnemar_exact_two_sided_p": mcnemar_exact_two_sided(
                    first_only, second_only
                ),
                "comparison_role": (
                    "primary" if {first, second} == {"M01", "M2-P100"}
                    else "secondary"
                )
            })
    result = pd.DataFrame(rows)
    result["bh_q_within_task_six_comparisons"] = np.nan
    for task, index in result.groupby("task").groups.items():
        result.loc[index, "bh_q_within_task_six_comparisons"] = bh_adjust(
            result.loc[index, "mcnemar_exact_two_sided_p"]
        )
    return result


def verify_completed(output_dir):
    output_dir = Path(output_dir)
    seal = json.loads((output_dir / "stage5a_completion.lock").read_text())
    for name, expected in seal["output_sha256"].items():
        if sha256_file(output_dir / name) != expected:
            raise RuntimeError(f"Completed output hash mismatch: {name}")
    print(json.dumps({
        "analysis_id": seal["analysis_id"],
        "status": "ALREADY_COMPLETED_VERIFIED",
        "output_dir": str(output_dir.resolve())
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Unified one-shot real-label N400 test: M0/M1/M01/M2-P100"
    )
    parser.add_argument("--m2-cache-dir", required=True, type=Path)
    parser.add_argument("--benchmark-cache-dir", required=True, type=Path)
    parser.add_argument("--crosswalk", required=True, type=Path)
    parser.add_argument("--fold-assignment", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--lock", type=Path,
        default=STAGE5A_REFERENCE / "model_lock_stage5a.json"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completion = args.output_dir / "stage5a_completion.lock"
    if completion.exists():
        verify_completed(args.output_dir)
        return

    start = time.time()
    lock = verify_lock(args.lock)
    units = validate_inputs(
        args.m2_cache_dir, args.benchmark_cache_dir, args.crosswalk,
        args.fold_assignment, lock, include_arrays=True
    )
    manifest = manifest_frame(
        units, args.crosswalk, args.fold_assignment, args.lock
    )
    digest = canonical_digest(
        manifest[[
            "subject", "task", "m2_cache_sha256", "benchmark_cache_sha256"
        ]].fillna("").to_dict("records")
    )
    config = {
        "spec_version": lock["spec_version"],
        "analysis_id": lock["analysis_id"], "models": lock["models"],
        "seed": lock["permutation"]["seed"],
        "n_permutations": lock["permutation"]["n_permutations"],
        "alpha": lock["permutation"]["one_sided_alpha"],
        "m2_population_lambdas": lock["m2"]["population_lambdas"],
        "input_manifest_digest": digest
    }
    config_path = args.output_dir / "stage5a_run_config.json"
    manifest_path = args.output_dir / "stage5a_input_manifest.csv"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError("Refusing resume: run configuration changed")
        old = pd.read_csv(manifest_path).fillna("")
        old_digest = canonical_digest(old[[
            "subject", "task", "m2_cache_sha256", "benchmark_cache_sha256"
        ]].to_dict("records"))
        if old_digest != digest:
            raise RuntimeError("Refusing resume: input files changed")
    else:
        atomic_json(config, config_path)
        atomic_csv(manifest, manifest_path)

    checkpoint_path = args.output_dir / "stage5a_checkpoint.csv"
    if checkpoint_path.exists():
        old = pd.read_csv(checkpoint_path)
        records = old.to_dict("records")
        counts = old.groupby(["subject", "task"]).model.nunique()
        done = set(counts[counts == len(lock["models"])].index)
        if (counts > len(lock["models"])).any():
            raise RuntimeError("Invalid checkpoint model counts")
        print(f"resuming after {len(done)} completed units", flush=True)
    else:
        records, done = [], set()

    n_perm = lock["permutation"]["n_permutations"]
    alpha = lock["permutation"]["one_sided_alpha"]
    variant_lambdas = {"M2-P100": lock["m2"]["population_lambdas"]}
    for unit_index, unit in enumerate(units):
        identity = (unit["subject"], unit["task"])
        if identity in done:
            continue
        arrays = unit["arrays"]
        rng = np.random.default_rng(np.random.SeedSequence([
            lock["permutation"]["seed"], unit_index
        ]))
        results = joint_permutation_test(
            arrays["fixed"], arrays["candidates"], arrays["m2_features"],
            arrays["y"], arrays["folds"], arrays["m1_centers"],
            lock["component"], arrays["inv_covs"], arrays["priors"],
            variant_lambdas, arrays["temporal_meta"], arrays["spatial_meta"],
            n_perm, rng
        )
        names = [result["model"] for result in results]
        if names != lock["models"]:
            raise RuntimeError(f"Model order mismatch: {names}")
        for result in results:
            model = result["model"]
            p_value = float(result["p"])
            records.append({
                "subject": unit["subject"], "task": unit["task"],
                "model": model, "n_trials": unit["n_trials"],
                "n_congruent": unit["n_congruent"],
                "n_incongruent": unit["n_incongruent"],
                "n_folds": unit["n_folds"], "n_permutations": n_perm,
                "z_observed": float(result["z"]),
                "effect_value": float(result["effect"]),
                "effect_units": (
                    "whitened_M2_score_not_microvolts"
                    if model == "M2-P100" else "microvolts"
                ),
                "se_value": float(result["se"]),
                "permutation_p": p_value,
                "detected_alpha_0_05": bool(p_value <= alpha),
                "omnibus_driver": result.get("driver", ""),
                "latency_median_ms": result.get("latency_median_ms", np.nan),
                "latency_iqr_ms": result.get("latency_iqr_ms", np.nan),
                "sigma_median_ms": result.get("sigma_median_ms", np.nan),
                "selected_spatial_center": result.get(
                    "spatial_center_mode", ""
                ),
                "selected_spatial_width": result.get(
                    "spatial_width_median", np.nan
                ),
                "population_lambda": result.get(
                    "population_lambda_median", np.nan
                )
            })
        atomic_csv(pd.DataFrame(records), checkpoint_path)
        print(
            f"completed {len(done) + (len(records) // len(lock['models']) - len(done))}"
            f"/{len(units)}: {unit['subject']} {unit['task']}", flush=True
        )

    raw = pd.DataFrame(records).sort_values(
        ["subject", "task", "model"]
    ).reset_index(drop=True)
    raw, detection_summary = summarize(raw, lock)
    wide = make_wide(raw)
    comparisons = pairwise_mcnemar(raw, lock)
    expected_rows = lock["input_contract"]["required_units"] * len(lock["models"])
    technical = bool(
        len(raw) == expected_rows
        and not raw.duplicated(["subject", "task", "model"]).any()
        and set(raw.model) == set(lock["models"])
        and np.isfinite(raw[[
            "z_observed", "effect_value", "se_value", "permutation_p"
        ]]).all().all()
        and raw.permutation_p.between(1.0 / (n_perm + 1), 1.0).all()
        and len(wide) == lock["input_contract"]["required_units"]
        and len(comparisons) == 12
        and (raw.loc[raw.model == "M2-P100", "population_lambda"] == 1.0).all()
    )
    if not technical:
        raise RuntimeError("Stage 5A final technical checks failed")

    outputs = {
        "stage5a_unit_model_results.csv": raw,
        "stage5a_unit_comparison_wide.csv": wide,
        "stage5a_detection_summary.csv": detection_summary,
        "stage5a_pairwise_mcnemar.csv": comparisons
    }
    for name, frame in outputs.items():
        atomic_csv(frame, args.output_dir / name)
    run_summary = {
        **config, "n_units": len(wide), "n_models": len(lock["models"]),
        "n_result_rows": len(raw), "n_active": int((wide.task == "N400Active").sum()),
        "n_passive": int((wide.task == "N400Passive").sum()),
        "technical_status": "PASS",
        "elapsed_seconds_this_invocation": time.time() - start,
        "important_note": (
            "This is the single unified real Incongruent-minus-Congruent reveal "
            "for locked M0, M1, M01, and M2-P100."
        )
    }
    atomic_json(run_summary, args.output_dir / "stage5a_run_summary.json")
    output_names = [
        "stage5a_run_config.json", "stage5a_input_manifest.csv",
        *outputs.keys(), "stage5a_run_summary.json"
    ]
    seal = {
        "analysis_id": lock["analysis_id"], "status": "COMPLETED_AND_SEALED",
        "output_sha256": {
            name: sha256_file(args.output_dir / name) for name in output_names
        },
        "important_note": "Rerunning verifies sealed files and does not recompute."
    }
    atomic_json(seal, completion)
    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
