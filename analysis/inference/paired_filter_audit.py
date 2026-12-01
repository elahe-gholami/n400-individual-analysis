"""Retrospective complete-item-pair sensitivity with matched-filter selection.

All temporal and spatial template selection is repeated for each pair sign flip.
Spatial covariance is frozen from the original label-blind training baseline.
Only complete item pairs enter the effects, training objective, and test statistic.

Participant-level outputs are written only to the required --output-dir.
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


def stat(sums, sumsq, n):
    var = np.maximum(0, (sumsq - sums * sums / n) / (n - 1))
    se = np.sqrt(var / n)
    return np.divide(sums / n, se, out=np.zeros_like(sums, dtype=float), where=se > 0)


def paired_data(unit, cw, cfg, core, paired_eligibility_column):
    a = unit['arrays']
    sub = cw[(cw.subject == unit['subject']) & (cw.task == unit['task']) & cw.eligible_primary_item_grouped_cv].sort_values('npz_trial_index_0based').reset_index(drop=True)
    sub['row'] = np.arange(len(sub))
    sub = sub[sub[paired_eligibility_column]]
    i0, i1 = [], []
    for _, group in sub.groupby('item_group'):
        if len(group) == 2 and set(group.npz_y) == {0, 1}:
            i0.append(int(group[group.npz_y == 0].row.iloc[0]))
            i1.append(int(group[group.npz_y == 1].row.iloc[0]))
    i0, i1 = np.asarray(i0), np.asarray(i1)
    folds = a['folds'][i0]
    if not np.array_equal(folds, a['folds'][i1]):
        raise RuntimeError('Members of a complete item pair do not share a fold.')
    fixed = -(a['fixed'][i1] - a['fixed'][i0])
    adaptive = -(a['candidates'][i1] - a['candidates'][i0])
    features = a['m2_features'].astype(float)
    filter_scores = {}
    for fold in np.unique(folds):
        weights, desc = core._candidate_weights(
            features[a['folds'] != fold], a['y'][a['folds'] != fold],
            a['inv_covs'][int(fold)], a['priors'], [1.0]
        )
        filter_scores[int(fold)] = np.column_stack([
            (features[i1, ti] - features[i0, ti]) @ weights[j]
            for j, (ti, pi, lam) in enumerate(desc)
        ])
    return fixed, adaptive, filter_scores, folds


def adaptive_stat(signs, scores, folds):
    n = signs.shape[1]
    total = np.zeros(len(signs)); total2 = np.zeros(len(signs))
    for fold in np.unique(folds):
        d = scores[int(fold)] if isinstance(scores, dict) else scores
        train = folds != fold; test = ~train; nt = int(train.sum())
        sums = signs[:, train] @ d[train]
        zs = stat(sums, np.sum(d[train] ** 2, axis=0)[None, :], nt)
        best = zs.argmax(axis=1)
        chosen = d[test][:, best].T * signs[:, test]
        total += chosen.sum(axis=1); total2 += (chosen ** 2).sum(axis=1)
    return stat(total, total2, n)


def all_stats(signs, fixed, adaptive, filter_scores, folds):
    z0 = stat(signs @ fixed, np.full(len(signs), np.sum(fixed ** 2)), len(fixed))
    z1 = adaptive_stat(signs, adaptive, folds)
    zf = adaptive_stat(signs, filter_scores, folds)
    return np.column_stack([z0, z1, np.maximum(z0, z1), zf])


def brute(signs, fixed, adaptive, filter_scores, folds):
    def z(values):
        return values.mean() / (values.std(ddof=1) / np.sqrt(len(values)))
    out = []
    for sign in signs:
        zs = [z(sign * fixed)]
        for source in [adaptive, filter_scores]:
            held = np.empty(len(fixed))
            for fold in np.unique(folds):
                d = source[int(fold)] if isinstance(source, dict) else source
                train = folds != fold; test = ~train
                train_values = d[train] * sign[train, None]
                scores = train_values.mean(0) / (train_values.std(axis=0, ddof=1) / np.sqrt(train.sum()))
                best = scores.argmax()
                held[test] = d[test, best] * sign[test]
            zs.append(z(held))
        out.append([zs[0], zs[1], max(zs[:2]), zs[2]])
    return np.asarray(out)


def main():
    parser = argparse.ArgumentParser(description='Run the 42-unit complete-item-pair sensitivity audit.')
    parser.add_argument('--input-dir', required=True, type=Path, help='External validation bundle root.')
    parser.add_argument('--output-dir', required=True, type=Path, help='Private output directory; outputs include participant identifiers.')
    args = parser.parse_args()
    data_root = args.input_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = REPO_ROOT / 'provenance' / 'reference'
    stage5a = base / 'n400_stage5a' / 'n400_unified_stage5a'
    sys.path.insert(0, str(stage5a))
    import stage5a_io as io
    import stage5a_core as core

    required = [
        data_root / 'features/m2_feature_cache',
        data_root / 'features/m2_stage4c_benchmark_cache',
        data_root / 'trial_item_crosswalk_final_v1_2/trial_item_crosswalk.csv',
        data_root / 'item_folds.csv',
        data_root / 'final_extensions_code_v1/config_final_extensions.json',
        data_root / 'final_extensions_v1/04_paired_item_permutation/paired_item_subject_results.csv',
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError('Missing required external inputs:\n' + '\n'.join(missing))

    cfg = json.loads(required[4].read_text(encoding='utf-8'))
    seed = int(cfg['global_seed']) + 404
    lock_path = stage5a / 'model_lock_stage5a.json'
    lock = io.verify_lock(lock_path)
    paired_eligibility_column = lock['input_contract']['eligibility_column']
    units = io.validate_inputs(required[0], required[1], required[2], required[3], lock, True)
    if len(units) != 42:
        raise RuntimeError(f'Expected 42 participant-task units, found {len(units)}')
    crosswalk = pd.read_csv(required[2])

    rows = []; start = time.time(); names = ['Fixed window', 'Latency adaptive', 'Combined omnibus', 'Spatiotemporal matched filter']
    validation = []
    for unit_index, unit in enumerate(units):
        fixed, adaptive, filter_scores, folds = paired_data(unit, crosswalk, cfg, core, paired_eligibility_column)
        rng = np.random.default_rng(np.random.SeedSequence([seed, unit_index]))
        observed = all_stats(np.ones((1, len(fixed))), fixed, adaptive, filter_scores, folds)[0]
        exceed = np.zeros(4, dtype=int)
        for offset in range(0, B, 250):
            signs = rng.choice([-1.0, 1.0], size=(min(250, B - offset), len(fixed)))
            z_values = all_stats(signs, fixed, adaptive, filter_scores, folds)
            if unit_index in [0, 1, 41] and offset == 0:
                reference = brute(signs[:20], fixed, adaptive, filter_scores, folds)
                error = float(np.max(np.abs(reference - z_values[:20])))
                if not np.allclose(reference, z_values[:20], atol=1e-10, rtol=1e-10):
                    raise RuntimeError('Vectorized statistic does not match the brute-force reference.')
                validation.append({'unit_index_anonymized': unit_index + 1, 'max_stat_error': error})
            exceed += (z_values >= observed).sum(axis=0)
        for j, name in enumerate(names):
            p_value = (1 + exceed[j]) / (1 + B)
            rows.append(dict(subject=unit['subject'], task=unit['task'], method=name,
                             n_pairs=len(fixed), z=observed[j], exceedances=int(exceed[j]),
                             permutations=B, permutation_p=p_value, detected=p_value <= .05))
        print(f'{unit_index + 1}/42 complete; elapsed {time.time() - start:.1f}s', flush=True)

    result = pd.DataFrame(rows)
    result['bh_q'] = np.nan
    for _, indices in result.groupby(['task', 'method']).groups.items():
        result.loc[indices, 'bh_q'] = io.bh_adjust(result.loc[indices, 'permutation_p'])
    result_path = out_dir / 'paired_filter_results.csv'
    result.to_csv(result_path, index=False)

    archived = pd.read_csv(required[5])
    archived['method'] = archived.model.map({'M0': names[0], 'M1': names[1], 'M01': names[2]})
    comparison = result.merge(archived, on=['subject', 'task', 'method'], suffixes=('_new', '_archived'))
    if len(comparison) != 126:
        raise RuntimeError(f'Expected 126 archived three-method comparison rows, found {len(comparison)}')
    z_diff = float(np.abs(comparison.z_new - comparison.z_archived).max())
    p_diff = float(np.abs(comparison.permutation_p_new - comparison.permutation_p_archived).max())
    pairs_agree = bool(
        (comparison.n_pairs == comparison.n_item_pairs).all()
        and np.allclose(comparison.z_new, comparison.z_archived, atol=1e-10, rtol=0)
        and np.allclose(comparison.permutation_p_new, comparison.permutation_p_archived, atol=1e-12, rtol=0)
    )
    summary = {
        'units': len(units), 'permutations_per_unit': B, 'seed': seed,
        'reference_checks': validation,
        'archived_pair_z_max_difference': z_diff,
        'archived_pair_p_max_difference': p_diff,
        'archived_pairs_agree': pairs_agree,
        'seconds': time.time() - start,
        'covariance': 'Frozen original fold-specific label-blind training-baseline covariance; incomplete pairs may contribute to this nuisance estimate, not supervised selection or the paired statistic.'
    }
    (out_dir / 'paired_filter_audit_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(result.assign(corrected=result.bh_q <= .05).groupby(['task', 'method']).agg(detected=('detected', 'sum'), corrected=('corrected', 'sum')).to_string())
    if not pairs_agree:
        raise RuntimeError('New complete-pair results do not match the archived reference for the shared three methods.')


if __name__ == '__main__':
    main()
