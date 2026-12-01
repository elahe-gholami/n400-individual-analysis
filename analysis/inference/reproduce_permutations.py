"""Reproduce the 168 archived empirical permutation tests.

All participant-level outputs are written only to the required --output-dir.
"""
from pathlib import Path
import argparse
import sys
import json
import time
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
B = 4999
NAMES = ['M0', 'M1', 'M01', 'M2-P100']
DISPLAY_NAMES = ['Fixed window', 'Latency adaptive', 'Combined omnibus', 'Spatiotemporal matched filter']


def welch_from_moments(s1, ss1, n1, s0, ss0, n0):
    var1 = np.maximum(0, (ss1 - s1 * s1 / n1) / (n1 - 1))
    var0 = np.maximum(0, (ss0 - s0 * s0 / n0) / (n0 - 1))
    se = np.sqrt(var1 / n1 + var0 / n0)
    return np.divide(s1 / n1 - s0 / n0, se, out=np.zeros_like(s1), where=se > 0)


def zscore(values, labels):
    n1 = labels.sum(1); n0 = labels.shape[1] - n1
    return welch_from_moments((values * labels).sum(1), (values ** 2 * labels).sum(1), n1,
                              (values * (1 - labels)).sum(1), (values ** 2 * (1 - labels)).sum(1), n0)


def adaptive_z(labels, matrices, folds):
    held = np.empty_like(labels, dtype=float)
    for fold in np.unique(folds):
        d = matrices[int(fold)] if isinstance(matrices, dict) else matrices
        train = folds != fold; test = ~train; lab = labels[:, train]; values = d[train]
        n1 = lab.sum(1)[:, None]; n0 = train.sum() - n1
        s1 = lab @ values; ss1 = lab @ (values * values)
        s0 = values.sum(0) - s1; ss0 = (values * values).sum(0) - ss1
        zs = welch_from_moments(s1, ss1, n1, s0, ss0, n0)
        best = zs.argmax(1)
        held[:, test] = d[test][:, best].T
    return zscore(held, labels)


def stats(labels, fixed, adaptive, matched, folds):
    z0 = zscore(np.broadcast_to(fixed, labels.shape), labels)
    z1 = adaptive_z(labels, adaptive, folds)
    zf = adaptive_z(labels, matched, folds)
    return np.column_stack([z0, z1, np.maximum(z0, z1), zf])


def main():
    parser = argparse.ArgumentParser(description='Reproduce the 168 archived empirical permutation tests.')
    parser.add_argument('--input-dir', required=True, type=Path, help='External validation-bundle root.')
    parser.add_argument('--output-dir', required=True, type=Path, help='Private output directory; results contain participant identifiers.')
    args = parser.parse_args()
    data_root = args.input_dir.resolve()
    out_dir = args.output_dir.resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    stage5a = REPO_ROOT / 'provenance/reference/n400_stage5a/n400_unified_stage5a'
    sys.path.insert(0, str(stage5a))
    import stage5a_io as io
    import stage5a_core as core

    required = [
        data_root / 'features/m2_feature_cache',
        data_root / 'features/m2_stage4c_benchmark_cache',
        data_root / 'trial_item_crosswalk_final_v1_2/trial_item_crosswalk.csv',
        data_root / 'item_folds.csv',
        data_root / 'stage5a_unified_locked_real/stage5a_unit_model_results.csv'
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError('Missing required external inputs:\n' + '\n'.join(missing))

    lock_path = stage5a / 'model_lock_stage5a.json'
    lock = io.verify_lock(lock_path)
    units = io.validate_inputs(required[0], required[1], required[2], required[3], lock, True)
    if len(units) != 42:
        raise RuntimeError(f'Expected 42 participant-task units, found {len(units)}')
    archived = pd.read_csv(required[4])
    if len(archived) != 168:
        raise RuntimeError(f'Expected 168 archived unit-model rows, found {len(archived)}')

    rows = []; start = time.time(); reference_checks = []
    for unit_index, unit in enumerate(units):
        arrays = unit['arrays']; folds = arrays['folds']; y = arrays['y']; features = arrays['m2_features']
        matched = {}
        for fold in np.unique(folds):
            weights, descriptors = core._candidate_weights(
                features[folds != fold], y[folds != fold], arrays['inv_covs'][int(fold)], arrays['priors'], [1.0]
            )
            matched[int(fold)] = np.column_stack([
                features[:, ti, :] @ weights[j]
                for j, (ti, pi, lam) in enumerate(descriptors)
            ])
        fixed = -arrays['fixed']; adaptive = -arrays['candidates']
        observed = stats(y[None, :].astype(float), fixed, adaptive, matched, folds)[0]
        rng = np.random.default_rng(np.random.SeedSequence([20260801, unit_index]))
        counts = np.zeros(4, dtype=int); counts99 = None
        for offset in range(0, B, 250):
            labels = np.stack([
                core.permute_within_folds(y, folds, rng)
                for _ in range(min(250, B - offset))
            ]).astype(float)
            z_values = stats(labels, fixed, adaptive, matched, folds)
            counts += (z_values >= observed).sum(0)
            if offset == 0:
                counts99 = (z_values[:99] >= observed).sum(0)
        if unit_index in [0, 1]:
            reference = core.joint_permutation_test(
                arrays['fixed'], arrays['candidates'], features, y, folds,
                arrays['m1_centers'], lock['component'], arrays['inv_covs'], arrays['priors'],
                {'M2-P100': [1.0]}, arrays['temporal_meta'], arrays['spatial_meta'], 99,
                np.random.default_rng(np.random.SeedSequence([20260801, unit_index]))
            )
            if not np.allclose([value['p'] for value in reference], (1 + counts99) / 100, rtol=0, atol=1e-12):
                raise RuntimeError('The vectorized 99-permutation check does not match the locked reference engine.')
            reference_checks.append({'unit_index_anonymized': unit_index + 1, 'original_engine_99_permutations_match': True})
        for j, model in enumerate(NAMES):
            p_value = (1 + counts[j]) / (1 + B)
            old = archived[(archived.subject == unit['subject']) & (archived.task == unit['task']) & (archived.model == model)]
            if len(old) != 1:
                raise RuntimeError(f'Missing/duplicate archived row for unit {unit_index + 1}, model {model}')
            old = old.iloc[0]
            rows.append(dict(subject=unit['subject'], task=unit['task'], model=model,
                             z=observed[j], z_error=observed[j] - old.z_observed,
                             permutation_p=p_value, archived_p=old.permutation_p,
                             p_error=p_value - old.permutation_p, exceedances=int(counts[j])))
        print(f'{unit_index + 1}/42 complete; elapsed {time.time() - start:.1f}s', flush=True)

    result = pd.DataFrame(rows)
    result['method'] = result['model'].map(dict(zip(NAMES, DISPLAY_NAMES)))
    result = result.drop(columns='model')
    result.to_csv(out_dir / 'full_permutation_reproduction.csv', index=False)
    summary = {
        'n_individual_tests': len(result),
        'permutations_per_test': B,
        'max_absolute_z_difference': float(result.z_error.abs().max()),
        'max_absolute_p_difference': float(result.p_error.abs().max()),
        'exact_p_matches': int((result.p_error.abs() < 1e-12).sum()),
        'reference_checks': reference_checks,
        'elapsed_seconds': time.time() - start,
        'note': 'Equivalent vectorized evaluation of the predefined-spatial-template procedure; same per-unit seeds and permutation label sequences as archived execution.'
    }
    (out_dir / 'full_permutation_reproduction_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if len(result) != 168 or summary['exact_p_matches'] != 168:
        raise RuntimeError('Full permutation reproduction did not match all 168 archived p-values exactly.')


if __name__ == '__main__':
    main()
