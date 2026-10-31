# External input contract for full feature-level validation

The public release intentionally excludes participant-level derived feature caches and participant identifiers. Exact reproduction of the 168 original individual permutation p-values and the 168 complete-item-pair tests requires a separate validation-input bundle derived from OpenNeuro ds004940 v1.0.1.

The private validation bundle used for release validation contains the frozen feature matrices, item/fold mappings, participant-level archived inference references, and regional participant waveforms required by the feature-level inference scripts. These are not included in the public GitHub package.

This release does **not** contain a complete continuous-EEG-to-feature extraction pipeline, so it cannot honestly reconstruct those frozen inputs directly from OpenNeuro. The public code therefore documents the expected input structure rather than pretending to provide an end-to-end raw-EEG reproduction that is not present in the project.

Aggregate CSV files under `results/` are analysis outputs summarized across participant backgrounds or recording units and contain no participant identifiers. They are retained to support figure/table verification; they are not raw EEG or participant-level source data.


Scripts that require participant-level inputs accept `--input-dir PATH` and should fail with a clear external-bundle message when those inputs are unavailable. The public-only rebuild entry point is `python rebuild_public_outputs.py`.
