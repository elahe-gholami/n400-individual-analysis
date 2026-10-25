# Methods and reproduction scope

## Data and task

The analysis uses preprocessed derivatives from 22 neurotypical adolescents in OpenNeuro ds004940, version 1.0.1. There are 21 usable active-judgment recordings and 21 usable ignored-speech recordings, with 20 participants contributing both. The eligible trial set contains 14,024 trials and 189 item groups. The active recording from participant 007 and the ignored-speech recording from participant 019 are absent from the main analysis for the documented quality-control reasons. Eligibility and the validity of these decisions have not been independently reconstructed from the EEG in this release.

During active judgment, participants evaluated sentence endings. During ignored speech, they watched a silent video and were instructed to ignore the spoken sentences. The contrast therefore includes differences in attention, visual stimulation, response requirements, and timing. It is not a selective manipulation of motor responding.

The original EEG preprocessing was performed by the dataset authors. The present manuscript concerns secondary analysis of the resulting epochs, not a new preprocessing pipeline.

## Individual tests

The fixed-window score averages voltage from 300–500 ms across Cz, CPz, Pz, C1, C2, CP1, CP2, P1, P2, P3, and P4. The contrast is incongruent minus congruent; negative effects have the expected direction.

The latency-adaptive analysis searches 31 candidate 50-ms windows with centers from 275 to 575 ms in 10-ms steps. Five folds are defined by item identity. Within each training set, the window with the largest directional Welch-type statistic is selected and then applied to the held-out items. Held-out scores are pooled for the final statistic.

The combined omnibus statistic is the maximum of the fixed-window and adaptive directional statistics. In the original code, window selection and the maximum are recomputed for each permutation. The resulting p-value accounts for the search within this specified procedure, not for all earlier development decisions made on the dataset. The selected effect is not interpreted as a single common amplitude measure across participants; precision summaries in this release use the fixed and adaptive measures separately.

The matched filter evaluates predefined temporal and spatial templates, using covariance estimates from label-blind training-baseline samples (−200 to 0 ms) and held-out trial scores. Temporal templates are centered over their 250–600-ms support and normalized to unit Euclidean norm. Spatial covariance uses 20% shrinkage toward the diagonal and a small ridge regularizer. The selected version uses predefined spatial templates rather than estimating a participant-specific spatial contribution. The temporal bank has five centers (320, 360, 400, 440, and 480 ms) and three Gaussian widths (45, 70, and 100 ms). Six spatial templates are centered on Cz, CPz, or Pz with two spatial widths. Its effect score is not measured in microvolts.

Original individual empirical tests used 4,999 within-fold label permutations and the corrected Monte Carlo formula (exceedances + 1)/(permutations + 1). The default reproduction command recalculates all four procedures with the original seeds and 4,999 permutations and compares their p-values against the archive. Item-grouped folds prevent the same item group entering training and testing. They do not by themselves establish exchangeability of all trial labels; the paired-item analysis is retained as a sensitivity check.

## Summary inference

Raw individual decisions use one-sided permutation p ≤ .05. Benjamini–Hochberg adjustment is recalculated within each method-by-task family of 21 participants. These corrections do not control errors across every analysis performed during project development.

Task comparisons use the 20 complete pairs, exact two-sided McNemar tests, and correction across the four method comparisons. Method comparisons use six paired comparisons within each task, with a separate correction for each task. Unadjusted percentile intervals for rate differences resample participants 10,000 times. With sparse discordant pairs, bootstrap intervals and exact McNemar tests need not give identical decisions; inferential statements follow the exact test and its stated correction.

## Simulation evaluation

The archived simulation contains 94,080 observations: 42 participant–task recordings × 16 scenarios × 20 repetitions × seven method variants. Each original inner test used 99 permutations. The 16 scenarios include a zero-amplitude condition, matched injections, temporal jitter, and spatial mismatches. These repetitions are available in the current archive despite an earlier report describing them as unavailable.

The new summary script first calculates a detection proportion for each participant within each task, scenario, and method. It then resamples those participant proportions 10,000 times. This preserves repeated observations within a participant instead of counting them as independent participants. The intervals describe variation across the sampled EEG backgrounds conditional on the finite archived simulations. They do not fully separate Monte Carlo error from between-participant variation, provide simultaneous coverage, or validate generalization to an independent cohort. Point estimates are unchanged.

The complete set of candidate variants remains in the input and output tables. Main figures display the four methods evaluated on the empirical contrast. Template selection was informed by the same simulation family; comparisons within that family are internal development results.

## Measurement precision and waveforms

Standardized measurement error estimates are imported from the archived within-session trial bootstrap. They quantify variability of the stated amplitude estimator under that resampling scheme, not test–retest reliability. Mean amplitude and peak amplitude are different quantities. No observed-effect-to-injected-peak threshold classification is retained.

The waveform plot uses 20 paired participants. Bootstrap participant indices are shared across tasks, with 10,000 replicates. Shading shows pointwise 95% intervals for each task's difference waveform, not a simultaneous significance band or a test of the task difference. Negative voltage is plotted upward.

## Complete-item-pair sensitivity

The default run recalculates 4,999 pair-level sign flips for all four methods. Only complete pairs enter supervised selection and final paired statistics; selection is repeated in each sign-flip sample. The original fold-specific baseline covariance is retained, so incomplete pairs may contribute to that label-blind nuisance estimate. The active comparison gives 12 combined-test and two matched-filter detections (exact p = .001953125; q = .01171875 across six method comparisons). The ignored-speech comparison is inconclusive (p = .375; q = .75). These results depend on pair-level symmetry or within-pair exchangeability assumptions.

## Reproducibility limits

Included hashes verify the delivered derivative files. They do not prove that earlier analysis choices were prospective, nor do they replace raw-data verification. This release does not resolve every question about original trial exchangeability, missing channels, or preprocessing. It does not fit the earlier exploratory mixed model: its nested item implementation and absent random slopes require a separate corrected specification before that analysis can support a claim.
