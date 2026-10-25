# Data dictionary

## Derived observations

`data/empirical_detection.csv` contains one row per participant, task and method (168 rows). The effect is incongruent minus congruent; negative voltage effects support the expected direction for amplitude tests. Matched-filter scores are not microvolts. `permutation_p` is the original one-sided p-value, and `bh_q_within_model_task` adjusts across 21 participants separately for each method and task.

`data/simulation_repetitions.csv.gz` contains 94,080 archived evaluations: 42 recordings × 16 scenarios × 20 repetitions × seven methods. Repetitions from the same recording are not independent participants. Summary confidence intervals resample participant-level proportions, preserving this grouping. Scenario labels in these archived inputs identify the generation settings; descriptive method names are used in the public figures.

`data/measurement_precision.csv` contains 84 amplitude-estimator summaries from the archived within-session bootstrap. These are not test–retest estimates. `data/paired_item_results.csv` contains the earlier paired sensitivity for three amplitude procedures; the newly executed four-method sensitivity is in `results/inference/paired_filter_results.csv`.

`data/roi_average_waveforms.npz` contains archived regional averages used for plotting; it is not continuous EEG. `data/window_sensitivity.csv` contains archived region/window sensitivity summaries.

## Feature arrays

`data/features/m2_feature_cache/` contains 42 spatiotemporal caches; `data/features/m2_stage4c_benchmark_cache/` contains 42 amplitude caches. Filenames identify a pseudonymous participant and task. The names are retained to match the archived input contract. The original loader in `provenance/reference/` validates shape, labels, item-fold consistency and trial counts with pickle loading disabled.

`data/item_folds.csv` records the original item-grouped folds. The crosswalk in `provenance/reference/trial_item_crosswalk_final_v1_2/` connects trial indices, condition labels, item groups and eligibility flags. Complete item pairs remain in one fold. The original label shuffles are restricted to folds but do not preserve pairs; the paired sensitivity uses pair-level sign flips.

## Integrity and generated results

`provenance/input_sha256.json` covers every immutable input, reference file and expected result. The runner stops when a file is missing or its bytes differ. Do not regenerate this manifest to bypass a failure without investigating the change. `docs/source_provenance.json` maps the older summary-release inputs to their original archived sources.

`results/inference/full_permutation_reproduction.csv` compares newly calculated statistics and p-values against original values. `results/inference/paired_filter_results.csv` includes the four-method pair-preserving analysis. Its `bh_q` adjusts across participants within a task and method. In contrast, `results/inference/paired_filter_method_comparisons.csv` adjusts six method comparisons within each task.

`results/run_status.json` is written only after a successful runner invocation. Its `mode` records whether inference was recomputed or only summaries were rebuilt. Timing and platform fields may differ between executions. Figures and PDF metadata may also differ by platform; tests assess numerical results, not image-byte identity.
