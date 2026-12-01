# REV4 reproducibility matrix

This matrix distinguishes public recomputation, reconciliation against supplied aggregate outputs, and manuscript-reported values that cannot be independently regenerated from the files supplied for this release.

| Manuscript item | Public file(s) | Status | Notes |
| --- | --- | --- | --- |
| Main Table 1 | `results/individual_detection.csv`; `manuscript_tables/main_table_1.csv` | Reconciled | Four methods × two tasks; 168 Stage 5A decisions are represented only as aggregate counts. |
| Main Table 2 | `results/paired_task_comparison.csv`; `manuscript_tables/main_table_2.csv` | Reconciled | Twenty complete participant pairs; exact McNemar and BH summaries. |
| Main Table 3 | `manuscript_tables/main_table_3.csv`; `results/paired_item_sensitivity.csv` | Partial | Fixed-window, latency-adaptive, and combined rows match the public aggregate summary. Matched-filter pair-preserving values are manuscript-reported; per-recording matched-filter pair outputs were not supplied. |
| Supplementary Table S1 | `manuscript_tables/supplementary_table_s01.csv`; `analysis/stage4c/model_spec_m2_stage4c.json` | Reconciled at specification level | Scenario definitions are included; participant-level cache pairs are not. |
| Supplementary Table S2 | `results/simulation_participant_bootstrap.csv`; `results/stage4c_power_summary.csv`; `manuscript_tables/supplementary_table_s02.csv` | Reconciled | 224/224 power estimates match; maximum absolute difference is approximately 4.76 × 10⁻¹⁰. |
| Supplementary Table S3 | `results/paired_method_comparison.csv`; `manuscript_tables/supplementary_table_s03.csv` | Reconciled | Original empirical paired method comparisons. |
| Supplementary Table S4 | `manuscript_tables/supplementary_table_s04.csv` | Manuscript-reported | The complete-pair per-recording matched-filter reference output and feature caches were not supplied. |
| Supplementary Table S5 | `results/window_sensitivity.csv`; `manuscript_tables/supplementary_table_s05.csv` | Reconciled | Fixed-window sensitivity summaries. |
| Supplementary Table S6 | `results/null_calibration.csv`; `manuscript_tables/supplementary_table_s06.csv` | Reconciled | Fourteen zero-amplitude task × method summaries. |
| Supplementary Table S7 | `results/measurement_precision.csv`; `manuscript_tables/supplementary_table_s07.csv` | Partial | Public aggregate file supports fixed-window and latency-adaptive rows. Combined-procedure rows are manuscript-reported because the per-recording SME source was not supplied. |
| Supplementary Table S8 | `manuscript_tables/supplementary_table_s08.csv` | Manuscript-reported | The private full-validation bundle and its 14-test regression environment were not supplied, so the reported private audit is not independently rerun here. |
| Supplementary Table S9 | `results/alpha_threshold_sensitivity.csv`; `manuscript_tables/supplementary_table_s09.csv` | Reconciled | Five p-value thresholds × two tasks. |
| Supplementary Table S10 | `results/waveform_template_summary.csv`; `manuscript_tables/supplementary_table_s10.csv` | Reconciled | Group/median temporal-shape summaries. |
| Supplementary Table S11 | `manuscript_tables/supplementary_table_s11.csv` | Manuscript-reported | The 42 Stage 4C benchmark/M2 cache pairs needed to rerun the alignment audit were not supplied. |
| Supplementary Table S12 | `manuscript_tables/supplementary_table_s12.csv` | Recomputed | Raw p ≤ .025 and BH counts recomputed from the supplied Stage 5A archive. |
| Supplementary Table S13 | `manuscript_tables/supplementary_table_s13.csv` | Recomputed | Exact McNemar comparisons at α = .025 and within-task BH correction recomputed from Stage 5A unit-level archive. |
| Supplementary Table S14 | `manuscript_tables/supplementary_table_s14.csv` | Manuscript-reported | Per-recording SME data needed to reproduce the association statistics were not supplied. |
| Supplementary Table S15 | `manuscript_tables/supplementary_table_s15.csv` | Recomputed | Twelve pairwise comparisons; task-specific BH, global BH, and Bonferroni values recomputed from the supplied Stage 5A archive. |
| Supplementary Table S16 | `manuscript_tables/supplementary_table_s16.csv` | Manuscript-reported | Per-recording ROI waveform diagnostics needed to reproduce the association statistics were not supplied. |
| Supplementary Table S17 | `results/combined_component_driver.csv`; `manuscript_tables/supplementary_table_s17.csv` | Recomputed/reconciled | Combined-test driver counts recomputed from the supplied Stage 5A archive and reconciled to the manuscript table. |
| Figures 2, 3, 5, S1, S3 | `rebuild_public_outputs.py` | Publicly rebuildable | Rebuilt from aggregate CSV files. Outputs are written to ignored `build/`. |
| Figures 1, 4, S2, S4, S5 | `figures/` | Static assets | Their participant-level waveform, precision, pair-count, or related source inputs are not included. Figure S5 is supplied as PNG/PDF only. |

## Reconciliation checks performed for v1.3.0

- Stage 4C power summary: 224 rows; exact match to the public participant-bootstrap power table to a maximum absolute difference of approximately 4.76 × 10⁻¹⁰.
- Stage 5A archive: 168 rows = 42 participant-task units × four methods; only aggregate counts are released.
- Main Table 1 and 2 summaries were checked against the public aggregate outputs.
- Supplementary Tables S12, S13, S15, and S17 were recomputed from the supplied Stage 5A archive and checked against the REV4 displayed values.
- The 14/14 private regression-test result in Supplementary Table S8 is not claimed as a public test result. The public test suite is separate and runs from this repository.

The missing source bundles are not replaced with invented data. If a complete external validation bundle becomes available later, the manuscript-reported rows can be independently regenerated and the matrix updated in a subsequent release.
