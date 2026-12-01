#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE5A_REFERENCE = REPO_ROOT / 'provenance' / 'reference' / 'n400_stage5a' / 'n400_unified_stage5a'
sys.path.insert(0, str(STAGE5A_REFERENCE))

from stage5a_io import validate_inputs, verify_lock


def main():
    parser = argparse.ArgumentParser(
        description="Validate unified Stage 5A inputs without testing a contrast"
    )
    parser.add_argument("--m2-cache-dir", required=True, type=Path)
    parser.add_argument("--benchmark-cache-dir", required=True, type=Path)
    parser.add_argument("--crosswalk", required=True, type=Path)
    parser.add_argument("--fold-assignment", required=True, type=Path)
    parser.add_argument(
        "--lock", type=Path,
        default=STAGE5A_REFERENCE / "model_lock_stage5a.json"
    )
    args = parser.parse_args()
    lock = verify_lock(args.lock)
    units = validate_inputs(
        args.m2_cache_dir, args.benchmark_cache_dir, args.crosswalk,
        args.fold_assignment, lock, include_arrays=False
    )
    tasks = [unit["task"] for unit in units]
    result = {
        "spec_version": lock["spec_version"],
        "analysis_id": lock["analysis_id"], "models": lock["models"],
        "n_units": len(units), "n_active": tasks.count("N400Active"),
        "n_passive": tasks.count("N400Passive"),
        "total_trials": sum(unit["n_trials"] for unit in units),
        "technical_status": "PASS",
        "important_note": "Validation computed no real condition contrast."
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
