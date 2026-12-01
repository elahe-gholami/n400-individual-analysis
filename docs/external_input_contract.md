# External input and output contract

## Public-only commands

Run these from the repository root:

```bash
python verify_public_release.py
python rebuild_public_outputs.py
```

The public-only figure rebuild writes generated files under the ignored `build/` directory. It does not modify tracked figure assets or the SHA-256 manifest.

## Full validation bundle

The scripts that operate on participant-level or feature-level inputs require a separate validation bundle. They require explicit input and output paths; generated participant-level outputs are never written into the public repository by default.

Expected validation-bundle paths include the relevant subset of:

```text
<validation-root>/
  data/
    empirical_detection.csv
    simulation_repetitions.csv.gz
    measurement_precision.csv
    paired_item_results.csv
    window_sensitivity.csv
    roi_average_waveforms.npz
  features/
    m2_feature_cache/*_m2cache.npz
    m2_stage4c_benchmark_cache/*_benchmark.npz
  trial_item_crosswalk_final_v1_2/trial_item_crosswalk.csv
  item_folds.csv
  stage5a_unified_locked_real/stage5a_unit_model_results.csv
  final_extensions_code_v1/config_final_extensions.json
  final_extensions_v1/04_paired_item_permutation/paired_item_subject_results.csv
  docs/source_provenance.json
  ... files referenced by release_path entries in source_provenance.json
```

Some archived validation bundles may place the `data/` directory at the root rather than under a wrapper folder. The `--input-dir` argument must point to the directory that contains the listed paths. Scripts validate required files before starting expensive computations.

## Participant-level scripts

All outputs from these commands can contain participant identifiers or per-recording statistics. Use an output folder outside the public Git repository.

```bash
python analysis/reproduce_results.py \
  --input-dir /path/to/validation_bundle \
  --output-dir /path/to/private/reproduced_summary

python analysis/robustness_diagnostics.py \
  --input-dir /path/to/validation_bundle \
  --output-dir /path/to/private/robustness_outputs

python analysis/inference/reproduce_permutations.py \
  --input-dir /path/to/validation_bundle \
  --output-dir /path/to/private/permutation_outputs

python analysis/inference/paired_filter_audit.py \
  --input-dir /path/to/validation_bundle \
  --output-dir /path/to/private/paired_filter_outputs

python analysis/render_publication_figures.py \
  --input-dir /path/to/validation_bundle \
  --output-dir /path/to/private/full_figure_rebuild
```

`analysis/reproduce_results.py` summarizes archived participant-level derivatives; it does not rerun the original 94,080 simulation repetitions. `analysis/inference/reproduce_permutations.py` reproduces the 168 empirical tests. `analysis/inference/paired_filter_audit.py` reproduces the 42 complete-item-pair units and compares the first three methods with the archived pair-level reference file.

## Stage 4A/4B/4C/5A drivers

The model/cache drivers also require external inputs and explicit output directories. Examples:

```bash
python analysis/stage4ab/build_m2_cache.py --help
python analysis/stage4ab/run_m2_null_calibration.py --help
python analysis/stage4c/build_stage4c_benchmark_cache.py --help
python analysis/stage4c/run_stage4c_power.py --help
python analysis/stage5a/run_stage5a_unified_locked_real.py --help
```

Use the synthetic smoke tests to verify code paths without real participant inputs:

```bash
python analysis/stage4c/run_stage4c_synthetic_smoke.py --output-dir /tmp/n400-stage4c-smoke
python analysis/stage5a/run_stage5a_synthetic_smoke.py --output-dir /tmp/n400-stage5a-smoke
```

The smoke tests are technical checks only; they do not test the empirical contrast or validate scientific conclusions.

## Privacy and release boundary

Do not commit raw EEG, source participant pseudonyms, participant-level feature caches, participant-level inference outputs, waveform arrays, private validation bundles, local absolute paths, credentials, or cache archives. The public repository should contain only source code, aggregate/de-identified outputs, static publication assets, and documentation. `tests/test_public_release.py` checks this boundary for the files in the release tree.

The public package does not include a complete continuous-EEG preprocessing pipeline. The source EEG dataset is available separately from OpenNeuro ds004940 v1.0.1.
