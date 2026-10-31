# Methods and reproduction scope

## Data and task

The analysis uses preprocessed derivatives from 22 neurotypical adolescents in OpenNeuro ds004940, version 1.0.1. There are 21 usable active-judgment recordings and 21 usable ignored-speech recordings, with 20 participants contributing both. The eligible trial set contains 14,024 trials and 189 item groups. One active recording and one ignored-speech recording are absent from the main analysis for the documented quality-control reasons; public OpenNeuro pseudonyms are not repeated in this public documentation. Eligibility and the validity of these decisions have not been independently reconstructed from the EEG in this release.

The source article referred to these paradigms as active and passive. In this repository, **active semantic judgment** denotes the source active condition, and **ignored speech** denotes the source passive condition. During active semantic judgment, participants evaluated sentence endings. During ignored speech, they watched a silent video and were instructed to ignore the spoken sentences. The contrast therefore includes differences in attention, visual stimulation, response requirements, and timing. It is not a selective manipulation of motor responding.

The original EEG preprocessing was performed by the dataset authors. The present manuscript concerns secondary analysis of the resulting epochs, not a new preprocessing pipeline.

## Individual tests

The fixed-window score averages voltage from 300–500 ms across Cz, CPz, Pz, C1, C2, CP1, CP2, P1, P2, P3, and P4. The contrast is incongruent minus congruent; negative effects have the expected direction.

The latency-adaptive analysis searches 31 candidate 50-ms windows with centers from 275 to 575 ms in 10-ms steps. Five folds are defined by item identity. Within each training set, the window with the largest directional Welch-type statistic is selected and then applied to the held-out items. Held-out scores are pooled for the final statistic.

The combined omnibus statistic is the maximum of the fixed-window and adaptive directional statistics. In the original code, window selection and the maximum are recomputed for each permutation. The resulting p-value accounts for the search within this specified procedure, not for all earlier development decisions made on the dataset. The selected effect is not interpreted as a single common amplitude measure across participants; precision summaries in this release use the fixed and adaptive measures separately.

The matched filter evaluates predefined temporal and spatial templates, using covariance estimates from label-blind training-baseline samples (−200 to 0 ms) and held-out trial scores. Temporal templates are centered over their 250–600-ms support and normalized to unit Euclidean norm. Spatial covariance uses 20% shrinkage toward the diagonal and a small ridge regularizer. The selected version uses predefined spatial templates rather than estimating a participant-specific spatial contribution. The temporal bank has five centers (320, 360, 400, 440, and 480 ms) and three Gaussian widths (45, 70, and 100 ms). Six spatial templates are centered on Cz, CPz, or Pz with two spatial widths. Its effect score is not measured in microvolts.

Original individual empirical tests used 4,999 within-fold label permutations and the corrected Monte Carlo formula (exceedances + 1)/(permutations + 1). The default reproduction command recalculates all four procedures with the original seeds and 4,999 permutations and compares their p-values against the archive. Item-grouped folds prevent the same item group entering training and testing. They do not by themselves establish exchangeability of all trial labels. The archived label-shuffle and complete-item-pair analyses are therefore reported side by side as co-primary empirical descriptions of method disagreement in this retrospective evaluation; the pair-preserving extension was added after the original discrepancy was known and is not prospective.

## Summary inference

Raw individual decisions use one-sided permutation p ≤ .05. Benjamini–Hochberg adjustment is recalculated within each method-by-task family of 21 participants. These corrections do not control errors across every analysis performed during project development.

Task comparisons use the 20 complete pairs, exact two-sided McNemar tests, and correction across the four method comparisons. Method comparisons use six paired comparisons within each task, with a separate correction for each task. Unadjusted percentile intervals for rate differences resample participants 10,000 times. With sparse discordant pairs, bootstrap intervals and exact McNemar tests need not give identical decisions; inferential statements follow the exact test and its stated correction.

## Simulation evaluation

The archived simulation contains 94,080 observations: 42 participant–task recordings × 16 scenarios × 20 repetitions × seven method variants. Each original inner test used 99 permutations. The 16 scenarios include a zero-amplitude condition, matched injections, temporal jitter, and spatial mismatches. The archived repetition-level results are included in this release and are summarized directly by the reproduction pipeline.

The new summary script first calculates a detection proportion for each participant within each task, scenario, and method. It then resamples those participant proportions 10,000 times. This preserves repeated observations within a participant instead of counting them as independent participants. The intervals describe variation across the sampled EEG backgrounds conditional on the finite archived simulations. They do not fully separate Monte Carlo error from between-participant variation, provide simultaneous coverage, or validate generalization to an independent cohort. Point estimates are unchanged.

The complete set of candidate variants remains in the input and output tables. Main figures display the four methods evaluated on the empirical contrast. Template selection was informed by the same simulation family; comparisons within that family reflect method-development simulations rather than independent validation. The model-lock record documents evaluation of predefined, 75% mixed, 50% mixed, and fully participant-adaptive spatial-template variants, with null/injection calibration preceding the locked real-label execution. It records the selected predefined-template filter and a combined null false-positive rate of 0.04524. Across the archived non-null injection scenarios, this predefined-template variant had the highest average detection probability among the four spatial-filter variants. That pattern is consistent with its retention, but the release does not retain a single scalar criterion that reconstructs the final choice among calibrated variants.

## Measurement precision and waveforms

Standardized measurement error estimates are imported from the archived within-session trial bootstrap. They quantify variability of the stated amplitude estimator under that resampling scheme, not test–retest reliability. Mean amplitude and peak amplitude are different quantities. No observed-effect-to-injected-peak threshold classification is retained.

The waveform plot uses 20 paired participants. Bootstrap participant indices are shared across tasks, with 10,000 replicates. Shading shows pointwise 95% intervals for each task's difference waveform, not a simultaneous significance band or a test of the task difference. Negative voltage is plotted upward.

## Complete-item-pair sensitivity

The default run recalculates 4,999 pair-level sign flips for all four methods. Only complete pairs enter supervised selection and final paired statistics; selection is repeated in each sign-flip sample. The original fold-specific baseline covariance is retained, so incomplete pairs may contribute to that label-blind nuisance estimate. The active comparison gives 12 combined-test and two matched-filter detections (exact p = .001953125; q = .01171875 across six method comparisons). The ignored-speech comparison is inconclusive (p = .375; q = .75). These results depend on pair-level symmetry or within-pair exchangeability assumptions.

## Reproducibility limits

Included hashes verify the delivered derivative files. They do not prove that earlier analysis choices were prospective, nor do they replace raw-data verification. This release does not resolve every question about original trial exchangeability, missing channels, or preprocessing. The exploratory mixed-effects analysis is not included in the inferential claims because its nested item implementation and absent random slopes would require a separate corrected specification.


## Post hoc robustness diagnostics (version 1.1.0)

Two analyses were added after the primary discrepancy was known and therefore remain explicitly post hoc. First, the archived empirical p-values for the combined test and predefined matched filter are thresholded at α = .01, .025, .05, .075, and .10. Paired discordance counts and exact two-sided McNemar p-values are recomputed at each threshold. The threshold series is a descriptive robustness display and is not treated as a new multiplicity-controlled confirmatory family.

Second, archived 11-channel regional incongruent-minus-congruent waveforms are restricted to 250–600 ms, matching the temporal support of the filter bank. The constant-component energy fraction is calculated as n·mean(waveform)^2 divided by total squared waveform energy. The 15 frozen Gaussian temporal shapes are reconstructed with centers 320–480 ms and widths 45, 70, and 100 ms. Cosine similarity is computed both after the original within-support mean-centering and for the otherwise identical uncentered Gaussian family. This isolates temporal compatibility. It does not reconstruct covariance-weighted spatial filtering and cannot establish that temporal mismatch caused a given individual decision.

These diagnostics are generated by `analysis/robustness_diagnostics.py` and summarized in `results/alpha_threshold_sensitivity.csv`, `results/waveform_template_diagnostics.csv`, and `results/waveform_template_summary.csv`.


## Public-release execution boundary

This GitHub package is a code-and-aggregate-output release. `verify_public_release.py` checks hashes and privacy. `rebuild_public_outputs.py` regenerates only figures supported by aggregate files present publicly. Participant-level scripts accept `--input-dir PATH` pointing to the external validation bundle and exit with a clear message when it is absent.
