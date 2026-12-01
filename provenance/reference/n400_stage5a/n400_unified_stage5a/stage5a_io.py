import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_LOCK = {
    "spec_version": "1.0.0-n400-stage5a-unified-real",
    "analysis_id": "N400-M0-M1-M01-M2P100-UNIFIED-REAL-20260801",
    "models": ["M0", "M1", "M01", "M2-P100"],
    "seed": 20260801,
    "n_permutations": 4999,
    "alpha": 0.05,
    "m2_lambdas": [1.0],
    "core_sha256": "f9c7267e4517984f3bf8a9118a90f75e7a5463f0e527868fddc7ce5649f4ffdf"
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def atomic_csv(frame, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def scalar_text(value):
    array = np.asarray(value).reshape(-1)
    return str(array[0]) if len(array) else ""


def verify_lock(lock_path):
    lock_path = Path(lock_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    observed = {
        "spec_version": lock.get("spec_version"),
        "analysis_id": lock.get("analysis_id"),
        "models": lock.get("models"),
        "seed": lock.get("permutation", {}).get("seed"),
        "n_permutations": lock.get("permutation", {}).get("n_permutations"),
        "alpha": lock.get("permutation", {}).get("one_sided_alpha"),
        "m2_lambdas": lock.get("m2", {}).get("population_lambdas"),
        "core_sha256": lock.get("core_sha256")
    }
    if observed != EXPECTED_LOCK:
        raise RuntimeError(
            "Stage 5A lock differs from the approved contract: "
            f"{observed} != {EXPECTED_LOCK}"
        )
    core_path = Path(__file__).with_name("stage5a_core.py")
    actual_core = sha256_file(core_path)
    if actual_core != lock["core_sha256"]:
        raise RuntimeError(
            f"stage5a_core.py hash mismatch: {actual_core} != {lock['core_sha256']}"
        )
    return lock


def load_eligible(crosswalk_path, fold_assignment_path, lock):
    crosswalk = pd.read_csv(crosswalk_path)
    assignment = pd.read_csv(fold_assignment_path)
    contract = lock["input_contract"]
    required = {
        "subject", "task", "npz_trial_index_0based", "npz_y", "condition",
        "item_group", contract["eligibility_column"]
    }
    missing = sorted(required - set(crosswalk.columns))
    if missing:
        raise ValueError(f"Crosswalk is missing: {missing}")
    if not {"item_group", contract["fold_column"]}.issubset(assignment.columns):
        raise ValueError("Fold assignment lacks item_group or item_fold")
    mapping = crosswalk[["npz_y", "condition"]].drop_duplicates()
    observed = {int(x.npz_y): str(x.condition) for x in mapping.itertuples()}
    if observed != {0: "Congruent", 1: "Incongruent"}:
        raise ValueError(f"Condition mapping is not locked: {observed}")
    eligible = crosswalk[
        crosswalk[contract["eligibility_column"]].astype(bool)
    ].copy()
    eligible = eligible.merge(
        assignment[["item_group", contract["fold_column"]]],
        on="item_group", how="left", validate="many_to_one"
    )
    if eligible[contract["fold_column"]].isna().any():
        raise ValueError("Eligible rows have missing item folds")
    return eligible


def inspect_pair(m2_path, benchmark_path, eligible, lock, include_arrays=False):
    contract = lock["input_contract"]
    with np.load(m2_path, allow_pickle=False) as z:
        required = {
            "subject", "task", "y", "folds", "features", "channels", "xyz",
            "priors", "temporal_meta", "spatial_center", "spatial_width",
            "inverse_covariances"
        }
        missing = sorted(required - set(z.files))
        if missing:
            raise ValueError(f"{m2_path.name}: missing arrays {missing}")
        subject, task = scalar_text(z["subject"]), scalar_text(z["task"])
        y = z["y"].astype(np.int8)
        folds = z["folds"].astype(int)
        features = z["features"].astype(np.float32)
        channels = z["channels"].astype(str)
        priors = z["priors"].astype(float)
        temporal_meta = z["temporal_meta"].astype(float)
        spatial_center = z["spatial_center"].astype(str)
        spatial_width = z["spatial_width"].astype(float)
        inv_array = z["inverse_covariances"].astype(float)
    with np.load(benchmark_path, allow_pickle=False) as b:
        required_b = {
            "subject", "task", "y", "folds", "times_ms", "m0_fixed",
            "m1_candidates", "m1_centers"
        }
        missing_b = sorted(required_b - set(b.files))
        if missing_b:
            raise ValueError(f"{benchmark_path.name}: missing arrays {missing_b}")
        if scalar_text(b["subject"]) != subject or scalar_text(b["task"]) != task:
            raise ValueError(f"Cache identity mismatch for {subject} {task}")
        by = b["y"].astype(np.int8)
        bfolds = b["folds"].astype(int)
        times = b["times_ms"].astype(float)
        fixed = b["m0_fixed"].astype(float)
        candidates = b["m1_candidates"].astype(float)
        centers = b["m1_centers"].astype(float)
    if not np.array_equal(y, by) or not np.array_equal(folds, bfolds):
        raise ValueError(f"M2/benchmark mismatch for {subject} {task}")
    sub = eligible[
        (eligible.subject.astype(str) == subject)
        & (eligible.task.astype(str) == task)
    ].sort_values("npz_trial_index_0based")
    expected_y = sub.npz_y.to_numpy(dtype=np.int8)
    expected_folds = sub[contract["fold_column"]].to_numpy(dtype=int)
    if not np.array_equal(y, expected_y):
        raise ValueError(f"Crosswalk label mismatch for {subject} {task}")
    if not np.array_equal(folds, expected_folds):
        raise ValueError(f"Fold mismatch for {subject} {task}")
    n = len(y)
    if features.shape != (
        n, contract["required_temporal_templates"],
        contract["required_m2_channels"]
    ):
        raise ValueError(f"M2 feature shape mismatch for {subject} {task}")
    if fixed.shape != (n,) or candidates.shape != (
        n, contract["required_m1_candidates"]
    ):
        raise ValueError(f"Benchmark feature shape mismatch for {subject} {task}")
    if len(centers) != contract["required_m1_candidates"]:
        raise ValueError(f"M1 center count mismatch for {subject} {task}")
    expected_centers = np.arange(275.0, 576.0, 10.0)
    if not np.array_equal(centers, expected_centers):
        raise ValueError(f"M1 centers changed for {subject} {task}")
    unique_folds = np.unique(folds)
    if not np.array_equal(
        unique_folds, np.arange(contract["required_folds_per_unit"])
    ):
        raise ValueError(f"Invalid folds for {subject} {task}: {unique_folds}")
    if len(channels) != contract["required_m2_channels"]:
        raise ValueError(f"Channel count mismatch for {subject} {task}")
    if priors.shape != (
        contract["required_spatial_priors"], contract["required_m2_channels"]
    ):
        raise ValueError(f"Prior shape mismatch for {subject} {task}")
    if temporal_meta.shape != (contract["required_temporal_templates"], 2):
        raise ValueError(f"Temporal metadata mismatch for {subject} {task}")
    expected_meta = np.column_stack([
        np.repeat(lock["m2"]["temporal_centers_ms"], 3),
        np.tile(lock["m2"]["temporal_sigma_ms"], 5)
    ])
    if not np.array_equal(temporal_meta, expected_meta):
        raise ValueError(f"M2 temporal bank changed for {subject} {task}")
    if list(spatial_center) != ["Cz", "Cz", "CPz", "CPz", "Pz", "Pz"]:
        raise ValueError(f"M2 spatial centers changed for {subject} {task}")
    if not np.array_equal(spatial_width, np.tile([0.5, 0.8], 3)):
        raise ValueError(f"M2 spatial widths changed for {subject} {task}")
    if inv_array.shape != (
        contract["required_folds_per_unit"], contract["required_m2_channels"],
        contract["required_m2_channels"]
    ):
        raise ValueError(f"Inverse covariance mismatch for {subject} {task}")
    for fold in unique_folds:
        for name, mask in {"test": folds == fold, "train": folds != fold}.items():
            if set(np.unique(y[mask])) != {0, 1}:
                raise ValueError(f"{subject} {task}: {name} fold {fold} lacks a class")
    numeric = [features, priors, inv_array, fixed, candidates, times]
    if not all(np.isfinite(value).all() for value in numeric):
        raise ValueError(f"Non-finite input for {subject} {task}")
    row = {
        "subject": subject, "task": task, "n_trials": int(n),
        "n_congruent": int((y == 0).sum()),
        "n_incongruent": int((y == 1).sum()),
        "n_folds": int(len(unique_folds)),
        "m2_cache_file": str(Path(m2_path).resolve()),
        "m2_cache_sha256": sha256_file(m2_path),
        "benchmark_cache_file": str(Path(benchmark_path).resolve()),
        "benchmark_cache_sha256": sha256_file(benchmark_path),
        "status": "PASS"
    }
    if include_arrays:
        row["arrays"] = {
            "y": y, "folds": folds, "m2_features": features,
            "inv_covs": {i: inv_array[i] for i in range(len(inv_array))},
            "priors": priors, "temporal_meta": temporal_meta,
            "spatial_meta": list(zip(spatial_center, spatial_width)),
            "fixed": fixed, "candidates": candidates, "m1_centers": centers
        }
    return row


def validate_inputs(m2_dir, benchmark_dir, crosswalk_path, fold_path, lock,
                    include_arrays=False):
    m2_files = sorted(Path(m2_dir).glob("*_m2cache.npz"))
    contract = lock["input_contract"]
    if len(m2_files) != contract["required_units"]:
        raise ValueError(f"Expected 42 M2 caches, found {len(m2_files)}")
    eligible = load_eligible(crosswalk_path, fold_path, lock)
    units = []
    for m2_path in m2_files:
        with np.load(m2_path, allow_pickle=False) as z:
            subject, task = scalar_text(z["subject"]), scalar_text(z["task"])
        benchmark_path = Path(benchmark_dir) / f"{subject}_task-{task}_benchmark.npz"
        if not benchmark_path.exists():
            raise FileNotFoundError(f"Missing benchmark cache: {benchmark_path}")
        units.append(inspect_pair(
            m2_path, benchmark_path, eligible, lock, include_arrays
        ))
    identities = [(x["subject"], x["task"]) for x in units]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate subject-task identities")
    counts = pd.Series([x["task"] for x in units]).value_counts().to_dict()
    expected = {
        "N400Active": contract["required_active_units"],
        "N400Passive": contract["required_passive_units"]
    }
    if counts != expected:
        raise ValueError(f"Task counts {counts} != {expected}")
    return units


def manifest_frame(units, crosswalk_path, fold_path, lock_path):
    rows = [{k: v for k, v in unit.items() if k != "arrays"} for unit in units]
    for kind, path in [
        ("crosswalk", crosswalk_path), ("fold_assignment", fold_path),
        ("model_lock", lock_path)
    ]:
        rows.append({
            "subject": "__PROVENANCE__", "task": kind, "n_trials": np.nan,
            "n_congruent": np.nan, "n_incongruent": np.nan, "n_folds": np.nan,
            "m2_cache_file": str(Path(path).resolve()),
            "m2_cache_sha256": sha256_file(path),
            "benchmark_cache_file": "", "benchmark_cache_sha256": "",
            "status": "PASS"
        })
    return pd.DataFrame(rows)


def bh_adjust(values):
    values = np.asarray(values, float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def binomial_greater(k, n, p0=0.05):
    return float(sum(
        math.comb(n, j) * p0 ** j * (1.0 - p0) ** (n - j)
        for j in range(k, n + 1)
    ))


def mcnemar_exact_two_sided(b, c):
    discordant = int(b + c)
    if discordant == 0:
        return 1.0
    lower = min(int(b), int(c))
    tail = sum(
        math.comb(discordant, j) * 0.5 ** discordant
        for j in range(lower + 1)
    )
    return float(min(1.0, 2.0 * tail))
