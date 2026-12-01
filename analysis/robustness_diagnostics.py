"""Post hoc robustness diagnostics for threshold dependence and temporal-template match.

These diagnostics do not redefine the primary analysis. They use archived empirical
permutation p-values and archived centroparietal waveforms to address two questions:
(1) whether the active combined-vs-filter disagreement is unique to alpha=.05, and
(2) whether the observed regional difference waveform resembles the mean-centered
temporal template family used by the matched filter.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
ROOT = PUBLIC_ROOT
RESULTS = ROOT / 'results'

THRESHOLDS = np.array([.01, .025, .05, .075, .10], dtype=float)
TASKS = ['Active judgment', 'Ignore speech']
COMBINED = 'Combined omnibus'
FILTER = 'Spatiotemporal matched filter'
CENTERS = [320., 360., 400., 440., 480.]
SIGMAS = [45., 70., 100.]
SUPPORT = (250., 600.)


def paired_exact(first, second):
    first = np.asarray(first, bool)
    second = np.asarray(second, bool)
    first_only = int(np.sum(first & ~second))
    second_only = int(np.sum(~first & second))
    n = first_only + second_only
    p = binomtest(first_only, n, .5).pvalue if n else 1.0
    return first_only, second_only, p


def threshold_sensitivity():
    empirical = pd.read_csv(ROOT / 'data/empirical_detection.csv')
    rows = []
    for task in TASKS:
        wide = (empirical[empirical.task == task]
                .pivot(index='subject', columns='method', values='permutation_p'))
        for alpha in THRESHOLDS:
            combined = wide[COMBINED] <= alpha
            filt = wide[FILTER] <= alpha
            co, fo, p = paired_exact(combined, filt)
            rows.append(dict(
                task=task, alpha=float(alpha), n=int(len(wide)),
                combined_detected=int(combined.sum()),
                filter_detected=int(filt.sum()),
                combined_minus_filter=float(combined.mean() - filt.mean()),
                combined_only=co, filter_only=fo,
                exact_mcnemar_p=float(p),
            ))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'alpha_threshold_sensitivity.csv', index=False,
               float_format='%.9g')
    return out


def temporal_banks(times):
    mask = (times >= SUPPORT[0]) & (times <= SUPPORT[1])
    t = times[mask]
    centered, raw, meta = [], [], []
    for center in CENTERS:
        for sigma in SIGMAS:
            g = -np.exp(-.5 * ((t - center) / sigma) ** 2)
            raw_g = g / max(np.linalg.norm(g), 1e-12)
            centered_g = g - g.mean()
            centered_g /= max(np.linalg.norm(centered_g), 1e-12)
            raw.append(raw_g)
            centered.append(centered_g)
            meta.append((center, sigma))
    return mask, np.asarray(centered), np.asarray(raw), meta


def waveform_template_diagnostics():
    with np.load(ROOT / 'data/roi_average_waveforms.npz', allow_pickle=False) as z:
        subjects = z['subjects'].astype(str)
        tasks = z['tasks'].astype(str)
        times = z['times_ms'].astype(float)
        waves = z['incongruent'].astype(float) - z['congruent'].astype(float)

    mask, centered, raw, meta = temporal_banks(times)
    n_samples = int(mask.sum())
    rows = []
    for subject, task, wave in zip(subjects, tasks, waves):
        w = wave[mask]
        norm = max(np.linalg.norm(w), 1e-12)
        total_energy = float(np.dot(w, w))
        mean_level = float(w.mean())
        constant_energy = float(n_samples * mean_level ** 2)
        constant_fraction = constant_energy / total_energy if total_energy > 0 else np.nan
        centered_cos = centered @ w / norm
        raw_cos = raw @ w / norm
        ci = int(np.argmax(centered_cos)); ri = int(np.argmax(raw_cos))
        rows.append(dict(
            subject=subject, task=task,
            mean_difference_250_600_uv=mean_level,
            constant_component_energy_fraction=constant_fraction,
            max_centered_template_cosine=float(centered_cos[ci]),
            centered_best_center_ms=float(meta[ci][0]),
            centered_best_sigma_ms=float(meta[ci][1]),
            max_uncentered_template_cosine=float(raw_cos[ri]),
            uncentered_best_center_ms=float(meta[ri][0]),
            uncentered_best_sigma_ms=float(meta[ri][1]),
        ))
    detailed = pd.DataFrame(rows)
    detailed.to_csv(RESULTS / 'waveform_template_diagnostics.csv', index=False,
                    float_format='%.9g')

    summaries = []
    for task in TASKS:
        g = detailed[detailed.task == task]
        task_waves = waves[tasks == task][:, mask]
        group_wave = task_waves.mean(axis=0)
        norm = max(np.linalg.norm(group_wave), 1e-12)
        total_energy = float(np.dot(group_wave, group_wave))
        mean_level = float(group_wave.mean())
        constant_fraction = (n_samples * mean_level ** 2 / total_energy
                             if total_energy > 0 else np.nan)
        centered_cos = centered @ group_wave / norm
        raw_cos = raw @ group_wave / norm
        ci = int(np.argmax(centered_cos)); ri = int(np.argmax(raw_cos))
        summaries.append(dict(
            task=task, n_recordings=int(len(g)),
            median_constant_component_energy_fraction=float(g.constant_component_energy_fraction.median()),
            iqr_constant_component_energy_fraction=float(g.constant_component_energy_fraction.quantile(.75)-g.constant_component_energy_fraction.quantile(.25)),
            median_max_centered_template_cosine=float(g.max_centered_template_cosine.median()),
            median_max_uncentered_template_cosine=float(g.max_uncentered_template_cosine.median()),
            group_mean_difference_250_600_uv=mean_level,
            group_constant_component_energy_fraction=constant_fraction,
            group_max_centered_template_cosine=float(centered_cos[ci]),
            group_centered_best_center_ms=float(meta[ci][0]),
            group_centered_best_sigma_ms=float(meta[ci][1]),
            group_max_uncentered_template_cosine=float(raw_cos[ri]),
            group_uncentered_best_center_ms=float(meta[ri][0]),
            group_uncentered_best_sigma_ms=float(meta[ri][1]),
        ))
    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / 'waveform_template_summary.csv', index=False,
                   float_format='%.9g')
    return detailed, summary


def main():
    global ROOT, RESULTS
    parser = argparse.ArgumentParser(description='Run post hoc robustness diagnostics from external participant-level inputs.')
    parser.add_argument('--input-dir', required=True, type=Path, help='External validation-bundle root containing data/.')
    parser.add_argument('--output-dir', required=True, type=Path, help='Private output directory for participant-level diagnostic results.')
    args = parser.parse_args()
    ROOT = args.input_dir.resolve()
    RESULTS = args.output_dir.resolve()
    required = [ROOT/'data/empirical_detection.csv', ROOT/'data/roi_average_waveforms.npz']
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        raise FileNotFoundError('Missing required external validation inputs:\n' + '\n'.join(missing))
    RESULTS.mkdir(parents=True, exist_ok=True)
    threshold = threshold_sensitivity()
    _, waveform = waveform_template_diagnostics()
    active = threshold[(threshold.task == 'Active judgment') & (threshold.alpha == .05)].iloc[0]
    active_wave = waveform[waveform.task == 'Active judgment'].iloc[0]
    print('Wrote alpha_threshold_sensitivity.csv, waveform_template_diagnostics.csv, and waveform_template_summary.csv')
    print(f"Active alpha=.05: combined={int(active.combined_detected)}, filter={int(active.filter_detected)}, p={active.exact_mcnemar_p:.6g}")
    print(f"Active group waveform: constant-energy fraction={active_wave.group_constant_component_energy_fraction:.3f}, centered-template cosine={active_wave.group_max_centered_template_cosine:.3f}, uncentered-template cosine={active_wave.group_max_uncentered_template_cosine:.3f}")




if __name__ == '__main__':
    main()
